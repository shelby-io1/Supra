"""RAG Evaluation runner: scores Recall@k, MRR, keyword coverage, answer accuracy, and latency."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend.ollama_client import OllamaError
from backend.rag.pipeline import RAGPipeline
from .cs_eval_dataset import CS_CORPUS_DOCS, GOLDEN_EVAL_SET

_CITATION_RE = re.compile(r"\[\d+\]")


def _keyword_match_ratio(text: str, keywords: List[str]) -> float:
    if not keywords:
        return 1.0
    lower = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lower)
    return hits / len(keywords)


class RAGEvalRunner:
    """Runs automated benchmarks over Supra's from-scratch RAG pipeline and persists run history."""

    def __init__(self, rag: RAGPipeline, eval_dir: Path) -> None:
        self.rag = rag
        self.eval_dir = Path(eval_dir)
        self.history_path = self.eval_dir / "history.jsonl"

    def dataset_info(self) -> Dict[str, Any]:
        counts: Dict[str, int] = defaultdict(int)
        for item in GOLDEN_EVAL_SET:
            counts[item["category"]] += 1
        return {
            "total_questions": len(GOLDEN_EVAL_SET),
            "corpus_documents": [d["filename"] for d in CS_CORPUS_DOCS],
            "categories": dict(counts),
            "sample_questions": GOLDEN_EVAL_SET[:5],
        }

    def seed_cs_corpus(
        self,
        chunk_size: int = 380,
        chunk_overlap: int = 60,
        embed_model: Optional[str] = "nomic-embed-text",
    ) -> Dict[str, Any]:
        """Ingest the 5 built-in CS reference documents into the RAG index."""
        ingested: List[Dict[str, Any]] = []
        warnings: List[str] = []
        for doc in CS_CORPUS_DOCS:
            res = self.rag.ingest_text(
                filename=doc["filename"],
                text=doc["content"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embed_model=embed_model,
            )
            ingested.append(res["document"])
            if res.get("warning") and res["warning"] not in warnings:
                warnings.append(res["warning"])
        return {
            "seeded_count": len(ingested),
            "documents": ingested,
            "warnings": warnings,
            "index": self.rag.status(),
        }

    def load_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        if not self.history_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with open(self.history_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return list(reversed(rows[-limit:]))

    def _append_history(self, summary: Dict[str, Any]) -> None:
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    def run(
        self,
        top_k: int = 4,
        mode: str = "hybrid",
        limit: int = 50,
        evaluate_generation: bool = False,
        chat_model: str = "llama3.2",
        embed_model: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.rag.status()["chunk_count"] == 0:
            raise ValueError("RAG index is empty. Click 'Seed 5 CS Docs' or upload documents first.")

        questions = GOLDEN_EVAL_SET[: max(1, min(int(limit), len(GOLDEN_EVAL_SET)))]
        t_start = time.perf_counter()

        details: List[Dict[str, Any]] = []
        retrieval_latencies: List[float] = []
        generation_latencies: List[float] = []
        cat_stats: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"total": 0, "hits": 0, "mrr_sum": 0.0, "kw_sum": 0.0, "ans_sum": 0.0}
        )

        effective_mode_seen = mode
        hits_total = 0
        mrr_sum = 0.0
        context_kw_sum = 0.0
        answer_acc_sum = 0.0
        citation_hits = 0
        gen_errors = 0

        for q in questions:
            expected_src = q["expected_source"].lower()
            expected_kws: List[str] = q["expected_keywords"]

            ret = self.rag.retrieve(
                query=q["question"],
                top_k=top_k,
                mode=mode,
                embed_model=embed_model,
            )
            effective_mode_seen = ret["effective_mode"]
            retrieval_latencies.append(float(ret["retrieval_ms"]))
            chunks = ret["results"]

            # Find first rank matching both expected source and at least one expected keyword
            matched_rank: Optional[int] = None
            for c in chunks:
                src_ok = c["source"].lower() == expected_src
                kw_ok = _keyword_match_ratio(c["text"], expected_kws) > 0.0
                if src_ok and kw_ok:
                    matched_rank = int(c["rank"])
                    break

            is_hit = matched_rank is not None
            rr = (1.0 / matched_rank) if matched_rank is not None else 0.0
            combined_context = "\n".join(c["text"] for c in chunks)
            ctx_kw_score = _keyword_match_ratio(combined_context, expected_kws)

            hits_total += int(is_hit)
            mrr_sum += rr
            context_kw_sum += ctx_kw_score

            answer_text: Optional[str] = None
            answer_accuracy: Optional[float] = None
            has_citation: Optional[bool] = None
            gen_ms: Optional[float] = None

            if evaluate_generation:
                try:
                    ans = self.rag.query(
                        question=q["question"],
                        chat_model=chat_model,
                        embed_model=embed_model,
                        top_k=top_k,
                        mode=mode,
                        temperature=0.1,
                    )
                    answer_text = ans["answer"]
                    gen_ms = float(ans["generation_ms"])
                    generation_latencies.append(gen_ms)
                    answer_accuracy = _keyword_match_ratio(answer_text, expected_kws)
                    has_citation = bool(_CITATION_RE.search(answer_text))
                    answer_acc_sum += answer_accuracy
                    citation_hits += int(has_citation)
                except OllamaError as exc:
                    gen_errors += 1
                    answer_text = f"[Ollama error: {exc}]"
                    answer_accuracy = 0.0
                    has_citation = False

            cs = cat_stats[q["category"]]
            cs["total"] += 1
            cs["hits"] += int(is_hit)
            cs["mrr_sum"] += rr
            cs["kw_sum"] += ctx_kw_score
            if answer_accuracy is not None:
                cs["ans_sum"] += answer_accuracy

            details.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "expected_source": q["expected_source"],
                    "matched_rank": matched_rank,
                    "hit": is_hit,
                    "reciprocal_rank": round(rr, 4),
                    "context_keyword_recall": round(ctx_kw_score, 4),
                    "retrieval_ms": ret["retrieval_ms"],
                    "top_source": chunks[0]["source"] if chunks else None,
                    "top_score": chunks[0]["score"] if chunks else 0.0,
                    "answer": answer_text,
                    "answer_accuracy": round(answer_accuracy, 4) if answer_accuracy is not None else None,
                    "has_citation": has_citation,
                    "generation_ms": gen_ms,
                }
            )

        n = len(questions)
        lat_arr = np.asarray(retrieval_latencies, dtype=np.float64)
        total_sec = round(time.perf_counter() - t_start, 2)

        by_category = {
            cat: {
                "total": int(st["total"]),
                "recall_at_k": round(st["hits"] / st["total"], 4),
                "mrr": round(st["mrr_sum"] / st["total"], 4),
                "context_keyword_recall": round(st["kw_sum"] / st["total"], 4),
                "answer_accuracy": (
                    round(st["ans_sum"] / st["total"], 4) if evaluate_generation else None
                ),
            }
            for cat, st in cat_stats.items()
        }

        run_id = f"eval-{int(time.time())}"
        summary: Dict[str, Any] = {
            "eval_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "num_questions": n,
            "top_k": top_k,
            "requested_mode": mode,
            "effective_mode": effective_mode_seen,
            "evaluate_generation": evaluate_generation,
            "chat_model": chat_model if evaluate_generation else None,
            "recall_at_k": round(hits_total / n, 4),
            "mrr": round(mrr_sum / n, 4),
            "context_keyword_recall": round(context_kw_sum / n, 4),
            "p50_retrieval_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_retrieval_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "answer_accuracy": round(answer_acc_sum / n, 4) if evaluate_generation else None,
            "citation_rate": round(citation_hits / n, 4) if evaluate_generation else None,
            "avg_generation_ms": (
                round(float(np.mean(generation_latencies)), 2) if generation_latencies else None
            ),
            "generation_errors": gen_errors,
            "elapsed_sec": total_sec,
            "by_category": by_category,
        }

        self._append_history(summary)
        return {
            "summary": summary,
            "results": details,
        }
