"""Retrieval contracts, dense vector search, neural re-ranking, and precision signals."""

from engineering_graphics_ai.retrieval.interfaces import Reranker, RetrievedChunk, Retriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker, FakeReranker
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever
from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.precision import (
    QueryIntent,
    classify_query_intent,
    compute_precision_bonus,
    extract_orientation_constraints,
    extract_primary_orientation,
    intent_alignment_score,
    object_relation_score,
    orientation_match_score,
    specificity_alignment_score,
)

__all__ = [
    "CrossEncoderReranker",
    "FakeReranker",
    "HybridKnowledgeRetriever",
    "KnowledgeRetriever",
    "QueryIntent",
    "Reranker",
    "RetrievedChunk",
    "Retriever",
    "classify_query_intent",
    "compute_precision_bonus",
    "extract_orientation_constraints",
    "extract_primary_orientation",
    "intent_alignment_score",
    "object_relation_score",
    "orientation_match_score",
    "specificity_alignment_score",
]