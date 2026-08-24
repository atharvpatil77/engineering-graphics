"""Deterministic retrieval evaluation metrics for Engineering Graphics benchmark."""

from __future__ import annotations

from typing import Sequence
from pydantic import BaseModel, Field


class RetrievalMetrics(BaseModel):
    """Retrieval performance metrics for a single evaluation question."""

    recall_at_1: float = Field(ge=0.0, le=1.0)
    recall_at_3: float = Field(ge=0.0, le=1.0)
    recall_at_5: float = Field(ge=0.0, le=1.0)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    first_relevant_rank: int | None = Field(
        default=None,
        description="1-based rank of the first expected KnowledgeUnit in retrieved results, or None.",
    )


class EvaluationSummary(BaseModel):
    """Aggregated retrieval metrics over an entire benchmark dataset."""

    question_count: int = Field(ge=0)
    mean_recall_at_1: float = Field(ge=0.0, le=1.0)
    mean_recall_at_3: float = Field(ge=0.0, le=1.0)
    mean_recall_at_5: float = Field(ge=0.0, le=1.0)
    mean_reciprocal_rank: float = Field(ge=0.0, le=1.0)


def recall_at_k(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str] | set[str],
    k: int,
) -> float:
    """Calculate Recall@k for a single question.

    Returns 1.0 if at least one expected KnowledgeUnit ID appears in the
    top-k retrieved IDs (1-indexed), and 0.0 otherwise.

    If k <= 0 or retrieved_ids is empty, returns 0.0.
    """
    if k <= 0 or not retrieved_ids or not expected_ids:
        return 0.0

    target_set = set(expected_ids)
    top_k_candidates = retrieved_ids[:k]

    return 1.0 if any(candidate in target_set for candidate in top_k_candidates) else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str] | set[str],
) -> float:
    """Calculate Reciprocal Rank (RR) for a single question.

    Returns 1 / (rank of the first expected KnowledgeUnit ID, 1-indexed).
    Returns 0.0 if no expected KnowledgeUnit ID is found in retrieved_ids.
    """
    if not retrieved_ids or not expected_ids:
        return 0.0

    target_set = set(expected_ids)
    for rank, candidate in enumerate(retrieved_ids, start=1):
        if candidate in target_set:
            return 1.0 / rank

    return 0.0


def first_relevant_rank(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str] | set[str],
) -> int | None:
    """Return the 1-based index of the first expected KnowledgeUnit in retrieved_ids, or None."""
    if not retrieved_ids or not expected_ids:
        return None

    target_set = set(expected_ids)
    for rank, candidate in enumerate(retrieved_ids, start=1):
        if candidate in target_set:
            return rank

    return None


def calculate_retrieval_metrics(
    retrieved_ids: Sequence[str],
    expected_ids: Sequence[str] | set[str],
) -> RetrievalMetrics:
    """Compute standard metrics (Recall@1, Recall@3, Recall@5, RR) for one question."""
    return RetrievalMetrics(
        recall_at_1=recall_at_k(retrieved_ids, expected_ids, k=1),
        recall_at_3=recall_at_k(retrieved_ids, expected_ids, k=3),
        recall_at_5=recall_at_k(retrieved_ids, expected_ids, k=5),
        reciprocal_rank=reciprocal_rank(retrieved_ids, expected_ids),
        first_relevant_rank=first_relevant_rank(retrieved_ids, expected_ids),
    )


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """Calculate Mean Reciprocal Rank across a sequence of reciprocal ranks."""
    if not reciprocal_ranks:
        return 0.0
    return float(sum(reciprocal_ranks) / len(reciprocal_ranks))


def aggregate_metrics(metrics_list: Sequence[RetrievalMetrics]) -> EvaluationSummary:
    """Aggregate a sequence of per-question RetrievalMetrics into an EvaluationSummary."""
    n = len(metrics_list)
    if n == 0:
        return EvaluationSummary(
            question_count=0,
            mean_recall_at_1=0.0,
            mean_recall_at_3=0.0,
            mean_recall_at_5=0.0,
            mean_reciprocal_rank=0.0,
        )

    return EvaluationSummary(
        question_count=n,
        mean_recall_at_1=round(sum(m.recall_at_1 for m in metrics_list) / n, 4),
        mean_recall_at_3=round(sum(m.recall_at_3 for m in metrics_list) / n, 4),
        mean_recall_at_5=round(sum(m.recall_at_5 for m in metrics_list) / n, 4),
        mean_reciprocal_rank=round(sum(m.reciprocal_rank for m in metrics_list) / n, 4),
    )
