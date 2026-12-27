"""Cross-encoder rerankers for second-stage candidate re-ranking."""

from __future__ import annotations

import threading
from typing import Sequence
from engineering_graphics_ai.retrieval.interfaces import Reranker, RetrievedChunk


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_MODEL_CACHE: dict[str, object] = {}
_MODEL_CACHE_LOCK = threading.Lock()


class CrossEncoderReranker:
    """Second-stage neural re-ranker using a cross-encoder model.

    Uses a thread-safe module-level cache so repeated instantiations never
    reload transformer weights on CPU-only laptops.
    """

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model = None  # Lazy initialization

    def _get_model(self):
        if self._model is not None:
            return self._model
        with _MODEL_CACHE_LOCK:
            if self.model_name not in _MODEL_CACHE:
                from sentence_transformers import CrossEncoder
                _MODEL_CACHE[self.model_name] = CrossEncoder(self.model_name)
            self._model = _MODEL_CACHE[self.model_name]
        return self._model

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Rerank a sequence of retrieved chunks against *query* using cross-attention.

        Args:
            query: The user's query string.
            chunks: Candidate chunks retrieved from the first-stage dense index.

        Returns:
            A new list of ``RetrievedChunk`` objects ordered by descending cross-encoder score.
        """
        if not chunks:
            return []

        model = self._get_model()

        # Format candidates with Title and Content for cross-attention
        pairs = [
            (query, f"Title: {chunk.title}\nContent: {chunk.content}")
            for chunk in chunks
        ]

        scores = model.predict(pairs)

        # Pair chunks with new scores and sort descending
        scored_chunks: list[RetrievedChunk] = []
        for chunk, score in zip(chunks, scores):
            dump = chunk.model_dump()
            dump["score"] = float(score)
            scored_chunks.append(RetrievedChunk.model_validate(dump))

        scored_chunks.sort(key=lambda c: c.score, reverse=True)
        return scored_chunks


class FakeReranker:
    """Deterministic in-memory reranker for testing without ML dependencies."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {}

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []

        scored_chunks: list[RetrievedChunk] = []
        for chunk in chunks:
            new_score = self.scores.get(chunk.id, chunk.score)
            dump = chunk.model_dump()
            dump["score"] = float(new_score)
            scored_chunks.append(RetrievedChunk.model_validate(dump))

        scored_chunks.sort(key=lambda c: c.score, reverse=True)
        return scored_chunks
