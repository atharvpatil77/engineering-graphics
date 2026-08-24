"""Lightweight experimental hybrid retrieval combining dense similarity and lexical/orientation signals."""

from __future__ import annotations

import re
from typing import Sequence

from engineering_graphics_ai.retrieval.interfaces import Reranker, RetrievedChunk, Retriever
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever

_ORIENTATION_PATTERNS = [
    "parallel to both hp and vp",
    "parallel to hp and perpendicular to vp",
    "parallel to vp and perpendicular to hp",
    "perpendicular to hp and parallel to vp",
    "perpendicular to vp and parallel to hp",
    "inclined to hp and parallel to vp",
    "inclined to vp and parallel to hp",
    "inclined to hp and perpendicular to vp",
    "inclined to vp and perpendicular to hp",
    "perpendicular to both hp and vp",
    "horizontal trace",
    "vertical trace",
    "equal circles inside a regular polygon",
    "equal circles touching adjacent",
    "classification of conics",
]


class HybridKnowledgeRetriever(Retriever):
    """Experimental hybrid retriever blending dense semantic search with lexical phrase boosting.

    Keeps the underlying dense retriever completely unmodified and adds non-destructive
    lexical precision for symmetric Engineering Graphics orientation phrases (HP vs VP).
    """

    def __init__(
        self,
        base_retriever: KnowledgeRetriever | None = None,
        alpha: float = 0.18,
        reranker: Reranker | None = None,
        candidate_depth: int = 15,
    ) -> None:
        self.base_retriever = base_retriever or KnowledgeRetriever()
        self.alpha = alpha
        self.reranker = reranker
        self.candidate_depth = candidate_depth

    def search(
        self,
        query: str,
        limit: int = 5,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks using hybrid dense + lexical orientation scoring."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k is not None:
            limit = top_k
        if limit < 1:
            raise ValueError("limit must be at least 1.")

        # 1. First-stage dense retrieval
        initial_limit = max(self.candidate_depth, limit * 2)
        candidates = self.base_retriever.search(query, top_k=initial_limit)
        if not candidates:
            return []

        # 2. Extract query key phrases and content words
        query_lower = query.lower()
        q_phrases = [p for p in _ORIENTATION_PATTERNS if p in query_lower]
        q_words = set(re.findall(r"\b[a-z0-9_]{3,}\b", query_lower))

        # 3. Rescore candidates with lexical / orientation bonus
        rescored: list[tuple[float, RetrievedChunk]] = []
        for chunk in candidates:
            chunk_text = f"{chunk.title} {chunk.content} {' '.join(chunk.key_concepts)}".lower()

            phrase_bonus = 0.0
            for p in q_phrases:
                if p in chunk_text:
                    phrase_bonus += 0.10

            title_words = set(re.findall(r"\b[a-z0-9_]{3,}\b", chunk.title.lower()))
            overlap = len(q_words & title_words) / max(len(title_words), 1)

            hybrid_score = chunk.score + self.alpha * (phrase_bonus + 0.05 * overlap)
            # Create updated chunk with boosted hybrid score
            updated_chunk = RetrievedChunk.model_validate({
                **chunk.model_dump(),
                "score": round(hybrid_score, 4),
            })
            rescored.append((hybrid_score, updated_chunk))

        rescored.sort(key=lambda x: x[0], reverse=True)
        top_candidates = [chunk for _, chunk in rescored[:initial_limit]]

        # 4. Optional second-stage cross-encoder reranking
        if self.reranker is not None:
            top_candidates = self.reranker.rerank(query, top_candidates)

        return top_candidates[:limit]
