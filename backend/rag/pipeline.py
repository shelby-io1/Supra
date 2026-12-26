"""End-to-end from-scratch RAG pipeline powered by local Ollama."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.ollama_client import OllamaError, ollama_chat, ollama_embed
from .chunker import chunk_text, extract_text_from_bytes
from .store import ScratchVectorStore

SYSTEM_PROMPT = (
    "You are Supra, a precise retrieval-augmented assistant. "
    "Answer the user's question using ONLY the provided numbered context snippets [1], [2], etc. "
    "Cite sources inline like [1] or [2] whenever you state a fact from the context. "
    "If the context does not contain the answer, clearly say you cannot find it in the uploaded documents."
)


def _slugify_doc_id(filename: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", filename.strip()).strip("-")
    return stem.lower() or f"doc-{int(time.time())}"


class RAGPipeline:
    """Coordinates document ingestion, from-scratch retrieval, and Ollama answer generation."""

    def __init__(self, index_dir: Path) -> None:
        self.store = ScratchVectorStore(index_dir=index_dir)

    def status(self) -> Dict[str, Any]:
        return {
            "document_count": len(self.store.documents),
            "chunk_count": len(self.store.chunks),
            "has_dense_embeddings": self.store.embeddings is not None,
            "embedding_dim": int(self.store.embeddings.shape[1]) if self.store.embeddings is not None else 0,
            "embed_model": self.store.embed_model,
            "documents": list(self.store.documents.values()),
        }

    def ingest_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        embed_model: Optional[str] = "nomic-embed-text",
    ) -> Dict[str, Any]:
        text = extract_text_from_bytes(filename, raw_bytes)
        return self.ingest_text(
            filename=filename,
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_model=embed_model,
        )

    def ingest_text(
        self,
        filename: str,
        text: str,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        embed_model: Optional[str] = "nomic-embed-text",
    ) -> Dict[str, Any]:
        doc_id = _slugify_doc_id(filename)
        chunks = chunk_text(
            text=text,
            doc_id=doc_id,
            source=filename,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No readable text could be extracted from '{filename}'.")

        embeddings: Optional[List[List[float]]] = None
        embed_warning: Optional[str] = None
        if embed_model:
            try:
                embeddings = ollama_embed([c.text for c in chunks], model=embed_model)
            except OllamaError as exc:
                embed_warning = f"Indexed with BM25 lexical search only (Ollama embedding skipped: {exc})"
                embeddings = None

        doc_summary = self.store.add_document(
            doc_id=doc_id,
            source=filename,
            chunks=chunks,
            embeddings=embeddings,
            embed_model=embed_model if embeddings is not None else None,
            char_count=len(text),
        )
        return {
            "document": doc_summary,
            "warning": embed_warning,
            "index": self.status(),
        }

    def delete_document(self, doc_id: str) -> bool:
        return self.store.delete_document(doc_id)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        embed_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        query_vec: Optional[List[float]] = None
        target_embed_model = embed_model or self.store.embed_model

        if mode != "bm25" and self.store.embeddings is not None and target_embed_model:
            try:
                vecs = ollama_embed([query], model=target_embed_model)
                query_vec = vecs[0] if vecs else None
            except OllamaError:
                query_vec = None

        results, effective_mode = self.store.search(
            query=query,
            query_embedding=query_vec,
            top_k=top_k,
            mode=mode,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "effective_mode": effective_mode,
            "retrieval_ms": round(elapsed_ms, 2),
            "results": results,
        }

    def query(
        self,
        question: str,
        chat_model: str = "llama3.2",
        embed_model: Optional[str] = None,
        top_k: int = 4,
        mode: str = "hybrid",
        temperature: float = 0.2,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        retrieval = self.retrieve(
            query=question,
            top_k=top_k,
            mode=mode,
            embed_model=embed_model,
        )
        citations = retrieval["results"]
        if not citations:
            raise ValueError("Knowledge base is empty. Upload at least one document before asking questions.")

        context_blocks = [
            f"[{c['rank']}] (source: {c['source']}, chunk #{c['chunk_index']})\n{c['text']}"
            for c in citations
        ]
        context_str = "\n\n".join(context_blocks)

        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            for turn in history[-6:]:
                role = turn.get("role")
                content = turn.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context_str}\n\nQuestion: {question}",
            }
        )

        gen = ollama_chat(messages=messages, model=chat_model, temperature=temperature)
        return {
            "question": question,
            "answer": gen["content"],
            "model": gen["model"],
            "effective_mode": retrieval["effective_mode"],
            "retrieval_ms": retrieval["retrieval_ms"],
            "generation_ms": gen["latency_ms"],
            "tokens_per_sec": gen["tokens_per_sec"],
            "citations": citations,
        }
