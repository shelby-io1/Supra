"""Unit tests for Supra's from-scratch RAG chunker, NumPy cosine store, and BM25 retriever."""

from __future__ import annotations

from pathlib import Path

from backend.rag.chunker import chunk_text
from backend.rag.store import ScratchVectorStore


def test_chunk_text_overlap_and_boundaries() -> None:
    text = (
        "Operating systems manage hardware resources and process scheduling.\n\n"
        "A deadlock happens when four Coffman conditions hold simultaneously: "
        "mutual exclusion, hold and wait, no preemption, and circular wait.\n\n"
        "Virtual memory uses page tables and a TLB to translate virtual addresses."
    )
    chunks = chunk_text(text, doc_id="os-notes", source="os_notes.md", chunk_size=120, chunk_overlap=25)
    assert len(chunks) >= 2
    assert all(c.doc_id == "os-notes" and c.source == "os_notes.md" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_scratch_vector_store_cosine_bm25_and_persistence(tmp_path: Path) -> None:
    index_dir = tmp_path / "rag_index"
    store = ScratchVectorStore(index_dir=index_dir)

    chunks = [
        *chunk_text(
            "Binary search runs in O(log n) time on sorted arrays by halving the search interval.",
            doc_id="dsa",
            source="dsa.md",
            chunk_size=300,
        ),
        *chunk_text(
            "TCP provides reliable ordered delivery using a three-way handshake and congestion control.",
            doc_id="net",
            source="networks.md",
            chunk_size=300,
        ),
    ]

    # Orthogonal synthetic embeddings: chunk 0 -> [1, 0, 0], chunk 1 -> [0, 1, 0]
    store.add_document(
        doc_id="dsa",
        source="dsa.md",
        chunks=[chunks[0]],
        embeddings=[[1.0, 0.0, 0.0]],
        embed_model="test-embed",
        char_count=len(chunks[0].text),
    )
    store.add_document(
        doc_id="net",
        source="networks.md",
        chunks=[chunks[1]],
        embeddings=[[0.0, 1.0, 0.0]],
        embed_model="test-embed",
        char_count=len(chunks[1].text),
    )

    # Dense cosine search
    dense_hits, eff_mode = store.search(
        query="sorted array search",
        query_embedding=[0.98, 0.02, 0.0],
        top_k=2,
        mode="dense",
    )
    assert eff_mode == "dense"
    assert dense_hits[0]["doc_id"] == "dsa"
    assert dense_hits[0]["dense_score"] is not None
    assert dense_hits[0]["dense_score"] > dense_hits[1]["dense_score"]

    # BM25 lexical search
    bm25_hits, eff_bm25 = store.search(
        query="TCP three-way handshake",
        query_embedding=None,
        top_k=2,
        mode="bm25",
    )
    assert eff_bm25 == "bm25"
    assert bm25_hits[0]["doc_id"] == "net"
    assert bm25_hits[0]["bm25_score"] > 0

    # Reload from disk and verify persistence + deletion
    reloaded = ScratchVectorStore(index_dir=index_dir)
    assert len(reloaded.chunks) == 2
    assert reloaded.embeddings is not None
    assert reloaded.embeddings.shape == (2, 3)

    assert reloaded.delete_document("dsa") is True
    assert len(reloaded.chunks) == 1
    assert reloaded.chunks[0]["doc_id"] == "net"
    assert reloaded.embeddings is not None
    assert reloaded.embeddings.shape == (1, 3)
