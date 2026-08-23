"""Typed retrieval contracts that preserve knowledge and provenance for RAG."""

from typing import Protocol

from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeUnit


class RetrievedChunk(KnowledgeUnit):
    """A retrieved knowledge unit with its vector-similarity score."""

    score: float


class Retriever(Protocol):
    def search(self, query: str, limit: int = 5) -> list[RetrievedChunk]: ...


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...
