"""Unit tests for reranker implementations and retriever-reranker integration."""

from __future__ import annotations

import pytest

from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk
from engineering_graphics_ai.retrieval.reranker import FakeReranker


def _make_chunk(cid: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid,
        knowledge_type="definition",
        title=f"Title {cid}",
        content=f"Content {cid}",
        module_id="M1",
        topic_id="M1-T01",
        source_id="S3-B",
        document_id="doc-1",
        content_unit_id=f"doc-1:page:001",
        page_number=1,
        score=score,
    )


def test_fake_reranker_reorders_chunks_by_score() -> None:
    chunks = [
        _make_chunk("KU-0001", score=0.9),
        _make_chunk("KU-0002", score=0.8),
        _make_chunk("KU-0003", score=0.7),
    ]

    # Reranker assigns higher score to KU-0003
    reranker = FakeReranker(scores={"KU-0003": 0.99, "KU-0001": 0.50, "KU-0002": 0.80})
    reranked = reranker.rerank("any query", chunks)

    assert len(reranked) == 3
    assert reranked[0].id == "KU-0003"
    assert reranked[0].score == 0.99
    assert reranked[1].id == "KU-0002"
    assert reranked[2].id == "KU-0001"


def test_fake_reranker_handles_empty_input() -> None:
    reranker = FakeReranker()
    assert reranker.rerank("query", []) == []


def test_fake_reranker_preserves_unmapped_chunks() -> None:
    chunks = [_make_chunk("KU-0001", score=0.4), _make_chunk("KU-0002", score=0.6)]
    reranker = FakeReranker(scores={"KU-0001": 0.9})
    reranked = reranker.rerank("query", chunks)

    assert reranked[0].id == "KU-0001"
    assert reranked[0].score == 0.9
    assert reranked[1].id == "KU-0002"
    assert reranked[1].score == 0.6


def test_retriever_search_uses_reranker_when_provided(tmp_path) -> None:
    """Test KnowledgeRetriever search with FakeReranker using fake embeddings."""
    from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever
    import numpy as np
    import json

    # Create dummy embeddings & metadata
    embs_path = tmp_path / "embeddings.npy"
    meta_path = tmp_path / "metadata.json"

    embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    np.save(embs_path, embs)

    metadata = [
        _make_chunk("KU-0001").model_dump(mode="json"),
        _make_chunk("KU-0002").model_dump(mode="json"),
    ]
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    class DummyEmbedder:
        def embed_text(self, text: str):
            return [1.0, 0.0]  # Perfectly matches KU-0001 dense score

    retriever = KnowledgeRetriever(
        embeddings_file=embs_path,
        metadata_file=meta_path,
        embedder=DummyEmbedder(),
    )

    # Dense only: KU-0001 is rank 1
    dense_results = retriever.search("query", limit=2)
    assert dense_results[0].id == "KU-0001"

    # With Reranker: KU-0002 promoted to rank 1
    reranker = FakeReranker(scores={"KU-0002": 0.95, "KU-0001": 0.10})
    reranked_results = retriever.search("query", limit=2, reranker=reranker)
    assert reranked_results[0].id == "KU-0002"
