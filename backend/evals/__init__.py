"""RAG Evaluation suite for Supra (50-question benchmark + metrics + history)."""

from .cs_eval_dataset import CS_CORPUS_DOCS, GOLDEN_EVAL_SET
from .runner import RAGEvalRunner

__all__ = ["CS_CORPUS_DOCS", "GOLDEN_EVAL_SET", "RAGEvalRunner"]
