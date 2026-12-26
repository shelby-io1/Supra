"""Unit tests for the 50-question RAG evaluation suite."""

from __future__ import annotations

from pathlib import Path

from backend.evals import CS_CORPUS_DOCS, GOLDEN_EVAL_SET, RAGEvalRunner
from backend.rag import RAGPipeline


def test_golden_eval_set_has_50_unique_questions() -> None:
    assert len(GOLDEN_EVAL_SET) == 50
    ids = [q["id"] for q in GOLDEN_EVAL_SET]
    assert len(set(ids)) == 50
    sources = {d["filename"] for d in CS_CORPUS_DOCS}
    for q in GOLDEN_EVAL_SET:
        assert q["expected_source"] in sources
        assert len(q["expected_keywords"]) >= 2


def test_50_question_retrieval_eval_and_history(tmp_path: Path) -> None:
    rag = RAGPipeline(index_dir=tmp_path / "rag_index")
    runner = RAGEvalRunner(rag=rag, eval_dir=tmp_path / "rag_evals")

    seed_res = runner.seed_cs_corpus(chunk_size=380, chunk_overlap=60, embed_model=None)
    assert seed_res["seeded_count"] == 5
    assert seed_res["index"]["chunk_count"] >= 15

    report = runner.run(top_k=4, mode="bm25", limit=50, evaluate_generation=False)
    summary = report["summary"]
    assert summary["num_questions"] == 50
    assert summary["effective_mode"] == "bm25"
    assert summary["recall_at_k"] >= 0.85
    assert summary["mrr"] >= 0.75
    assert len(summary["by_category"]) == 5
    assert len(report["results"]) == 50

    history = runner.load_history()
    assert len(history) == 1
    assert history[0]["eval_id"] == summary["eval_id"]
