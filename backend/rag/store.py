"""From-scratch NumPy cosine-similarity vector store + BM25 hybrid retriever."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .chunker import TextChunk

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize_bm25(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class ScratchVectorStore:
    """Persistent, zero-dependency vector + BM25 index built purely with NumPy and Python."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.meta_path = self.index_dir / "metadata.json"
        self.emb_path = self.index_dir / "embeddings.npy"

        self.documents: Dict[str, Dict[str, Any]] = {}
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None  # shape: (N, D), L2-normalized float32
        self.embed_model: Optional[str] = None

        # Precomputed BM25 statistics
        self._doc_tokens: List[List[str]] = []
        self._doc_tf: List[Counter] = []
        self._df: Counter = Counter()
        self._avgdl: float = 0.0

        self.load()

    def _rebuild_bm25_stats(self) -> None:
        self._doc_tokens = [tokenize_bm25(c["text"]) for c in self.chunks]
        self._doc_tf = [Counter(toks) for toks in self._doc_tokens]
        df: Counter = Counter()
        total_len = 0
        for tf, toks in zip(self._doc_tf, self._doc_tokens):
            total_len += len(toks)
            for term in tf.keys():
                df[term] += 1
        self._df = df
        self._avgdl = (total_len / len(self.chunks)) if self.chunks else 0.0

    def load(self) -> None:
        if not self.meta_path.exists():
            self.documents = {}
            self.chunks = []
            self.embeddings = None
            self.embed_model = None
            self._rebuild_bm25_stats()
            return

        with open(self.meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.documents = meta.get("documents", {})
        self.chunks = meta.get("chunks", [])
        self.embed_model = meta.get("embed_model")

        if self.emb_path.exists() and len(self.chunks) > 0:
            arr = np.load(self.emb_path)
            if arr.ndim == 2 and arr.shape[0] == len(self.chunks):
                self.embeddings = arr.astype(np.float32, copy=False)
            else:
                self.embeddings = None
        else:
            self.embeddings = None

        self._rebuild_bm25_stats()

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "embed_model": self.embed_model,
            "documents": self.documents,
            "chunks": self.chunks,
        }
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        if self.embeddings is not None and len(self.chunks) > 0:
            np.save(self.emb_path, self.embeddings.astype(np.float32, copy=False))
        elif self.emb_path.exists():
            self.emb_path.unlink()

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=-1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (mat / norms).astype(np.float32)

    def add_document(
        self,
        doc_id: str,
        source: str,
        chunks: List[TextChunk],
        embeddings: Optional[List[List[float]]] = None,
        embed_model: Optional[str] = None,
        char_count: int = 0,
    ) -> Dict[str, Any]:
        """Add or replace a document's chunks and optional dense embeddings."""
        # If replacing an existing doc_id, remove old chunks first
        if doc_id in self.documents:
            self.delete_document(doc_id, save_after=False)

        chunk_dicts = [asdict(c) for c in chunks]
        start_idx = len(self.chunks)
        self.chunks.extend(chunk_dicts)

        if embeddings is not None and len(embeddings) == len(chunks) and len(chunks) > 0:
            new_arr = self._l2_normalize(np.asarray(embeddings, dtype=np.float32))
            if self.embeddings is not None and self.embeddings.shape[0] == start_idx:
                if self.embeddings.shape[1] == new_arr.shape[1]:
                    self.embeddings = np.vstack([self.embeddings, new_arr])
                else:
                    # Dimension changed (different embedding model); reset dense matrix to avoid mismatch
                    self.embeddings = None
            elif start_idx == 0:
                self.embeddings = new_arr
            else:
                # Previous chunks lacked dense embeddings; keep BM25-only until re-indexed
                self.embeddings = None
            if self.embeddings is not None:
                self.embed_model = embed_model
        else:
            # Mixed dense + non-dense chunks -> disable dense matrix to keep row alignment exact
            if len(chunks) > 0:
                self.embeddings = None

        doc_summary = {
            "doc_id": doc_id,
            "source": source,
            "chunk_count": len(chunks),
            "char_count": char_count,
            "has_embeddings": self.embeddings is not None,
            "embed_model": self.embed_model if self.embeddings is not None else None,
        }
        self.documents[doc_id] = doc_summary
        self._rebuild_bm25_stats()
        self.save()
        return doc_summary

    def delete_document(self, doc_id: str, save_after: bool = True) -> bool:
        if doc_id not in self.documents:
            return False

        keep_indices = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        self.chunks = [self.chunks[i] for i in keep_indices]
        if self.embeddings is not None:
            if keep_indices:
                self.embeddings = self.embeddings[keep_indices]
            else:
                self.embeddings = None
                self.embed_model = None

        del self.documents[doc_id]
        self._rebuild_bm25_stats()
        if save_after:
            self.save()
        return True

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n = len(self.chunks)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        q_terms = tokenize_bm25(query)
        scores = np.zeros(n, dtype=np.float32)
        if not q_terms or self._avgdl == 0.0:
            return scores

        for term in q_terms:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for i, (tf_map, toks) in enumerate(zip(self._doc_tf, self._doc_tokens)):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = len(toks)
                denom = tf + k1 * (1.0 - b + b * (dl / self._avgdl))
                scores[i] += idf * ((tf * (k1 + 1.0)) / denom)

        return scores

    def search(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.65,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Search indexed chunks using pure NumPy cosine similarity, BM25, or hybrid fusion."""
        n = len(self.chunks)
        if n == 0:
            return [], "empty"

        has_dense = (
            self.embeddings is not None
            and query_embedding is not None
            and len(query_embedding) == self.embeddings.shape[1]
        )

        bm25_raw = self._bm25_scores(query)
        bm25_max = float(bm25_raw.max()) if n > 0 else 0.0
        bm25_norm = (bm25_raw / bm25_max) if bm25_max > 0.0 else np.zeros(n, dtype=np.float32)

        dense_raw = np.zeros(n, dtype=np.float32)
        if has_dense and self.embeddings is not None:
            q_vec = self._l2_normalize(np.asarray(query_embedding, dtype=np.float32))
            dense_raw = self.embeddings @ q_vec  # exact cosine similarity in [-1, 1]
        dense_norm = np.clip((dense_raw + 1.0) * 0.5, 0.0, 1.0)

        effective_mode = mode
        if mode == "dense" and has_dense:
            final_scores = dense_raw
        elif mode == "bm25" or not has_dense:
            effective_mode = "bm25"
            final_scores = bm25_raw
        else:
            effective_mode = "hybrid"
            final_scores = alpha * dense_norm + (1.0 - alpha) * bm25_norm

        k = max(1, min(int(top_k), n))
        top_indices = np.argsort(-final_scores)[:k]

        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(top_indices, start=1):
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"],
                    "text": chunk["text"],
                    "score": round(float(final_scores[idx]), 4),
                    "dense_score": round(float(dense_raw[idx]), 4) if has_dense else None,
                    "bm25_score": round(float(bm25_raw[idx]), 4),
                }
            )
        return results, effective_mode
