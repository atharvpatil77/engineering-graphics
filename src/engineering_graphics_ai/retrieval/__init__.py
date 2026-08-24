"""Retrieval contracts, dense vector search, and neural re-ranking."""

from engineering_graphics_ai.retrieval.interfaces import Reranker, RetrievedChunk, Retriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker, FakeReranker
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever

__all__ = [
    "CrossEncoderReranker",
    "FakeReranker",
    "KnowledgeRetriever",
    "Reranker",
    "RetrievedChunk",
    "Retriever",
]