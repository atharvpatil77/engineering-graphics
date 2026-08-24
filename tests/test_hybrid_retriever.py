"""Unit tests for experimental HybridKnowledgeRetriever."""

from __future__ import annotations

import pytest

from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker


def test_hybrid_retriever_initialization() -> None:
    retriever = HybridKnowledgeRetriever()
    assert retriever.alpha == 0.18
    assert retriever.base_retriever is not None


def test_hybrid_retriever_empty_query_raises() -> None:
    retriever = HybridKnowledgeRetriever()
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.search("   ")


def test_hybrid_retriever_search_returns_chunks() -> None:
    retriever = HybridKnowledgeRetriever()
    results = retriever.search("What is an isometric scale?", limit=3)
    assert len(results) == 3
    assert all(isinstance(r, RetrievedChunk) for r in results)
    assert results[0].score > 0.0


def test_hybrid_retriever_resolves_hp_vp_symmetry() -> None:
    """Test that the full Hybrid + CrossEncoder pipeline resolves orthogonal HP/VP symmetry.

    With enriched multi-step procedural text in P0 KUs, neural cross-attention evaluates
    exact orientation alignment to rank KU-0076 over its sibling KU-0077.
    """
    reranker = CrossEncoderReranker()
    retriever = HybridKnowledgeRetriever(reranker=reranker)
    results = retriever.search(
        "If a line is perpendicular to HP and parallel to VP, how do its projections appear?",
        limit=1,
    )
    assert len(results) == 1
    assert results[0].id == "KU-0076"
