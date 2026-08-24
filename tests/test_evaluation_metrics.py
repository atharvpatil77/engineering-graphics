"""Unit tests for retrieval evaluation metrics."""

from __future__ import annotations

import pytest

from engineering_graphics_ai.evaluation.metrics import (
    RetrievalMetrics,
    aggregate_metrics,
    calculate_retrieval_metrics,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)


# ---------------------------------------------------------------------------
# recall_at_k tests
# ---------------------------------------------------------------------------

def test_recall_at_k_hit_at_rank_one() -> None:
    retrieved = ["KU-0001", "KU-0002", "KU-0003"]
    expected = ["KU-0001"]

    assert recall_at_k(retrieved, expected, k=1) == 1.0
    assert recall_at_k(retrieved, expected, k=3) == 1.0
    assert recall_at_k(retrieved, expected, k=5) == 1.0


def test_recall_at_k_hit_at_rank_three() -> None:
    retrieved = ["KU-0005", "KU-0006", "KU-0001", "KU-0008"]
    expected = ["KU-0001"]

    assert recall_at_k(retrieved, expected, k=1) == 0.0
    assert recall_at_k(retrieved, expected, k=2) == 0.0
    assert recall_at_k(retrieved, expected, k=3) == 1.0
    assert recall_at_k(retrieved, expected, k=5) == 1.0


def test_recall_at_k_multiple_expected_kus() -> None:
    retrieved = ["KU-0010", "KU-0026", "KU-0027"]
    expected = ["KU-0026", "KU-0027"]

    # First relevant is at rank 2
    assert recall_at_k(retrieved, expected, k=1) == 0.0
    assert recall_at_k(retrieved, expected, k=2) == 1.0
    assert recall_at_k(retrieved, expected, k=3) == 1.0


def test_recall_at_k_no_match() -> None:
    retrieved = ["KU-0001", "KU-0002", "KU-0003"]
    expected = ["KU-0099"]

    assert recall_at_k(retrieved, expected, k=1) == 0.0
    assert recall_at_k(retrieved, expected, k=5) == 0.0


def test_recall_at_k_edge_cases() -> None:
    # Empty inputs or invalid k
    assert recall_at_k([], ["KU-0001"], k=5) == 0.0
    assert recall_at_k(["KU-0001"], [], k=5) == 0.0
    assert recall_at_k(["KU-0001"], ["KU-0001"], k=0) == 0.0
    assert recall_at_k(["KU-0001"], ["KU-0001"], k=-1) == 0.0


# ---------------------------------------------------------------------------
# reciprocal_rank tests
# ---------------------------------------------------------------------------

def test_reciprocal_rank_first_position() -> None:
    retrieved = ["KU-0001", "KU-0002"]
    expected = ["KU-0001"]

    assert reciprocal_rank(retrieved, expected) == 1.0


def test_reciprocal_rank_second_position() -> None:
    retrieved = ["KU-0002", "KU-0001"]
    expected = ["KU-0001"]

    assert reciprocal_rank(retrieved, expected) == 0.5


def test_reciprocal_rank_third_position() -> None:
    retrieved = ["KU-0002", "KU-0003", "KU-0001"]
    expected = ["KU-0001"]

    assert pytest.approx(reciprocal_rank(retrieved, expected)) == 1.0 / 3.0


def test_reciprocal_rank_multiple_expected_takes_highest_rank() -> None:
    retrieved = ["KU-0003", "KU-0001", "KU-0002"]
    expected = ["KU-0002", "KU-0001"]

    # KU-0001 is at rank 2 (reciprocal rank = 1/2)
    assert reciprocal_rank(retrieved, expected) == 0.5


def test_reciprocal_rank_no_match() -> None:
    retrieved = ["KU-0001", "KU-0002"]
    expected = ["KU-0099"]

    assert reciprocal_rank(retrieved, expected) == 0.0


def test_reciprocal_rank_empty_inputs() -> None:
    assert reciprocal_rank([], ["KU-0001"]) == 0.0
    assert reciprocal_rank(["KU-0001"], []) == 0.0


# ---------------------------------------------------------------------------
# calculate_retrieval_metrics & aggregate_metrics
# ---------------------------------------------------------------------------

def test_calculate_retrieval_metrics_produces_consistent_model() -> None:
    metrics = calculate_retrieval_metrics(
        retrieved_ids=["KU-0005", "KU-0006", "KU-0001"],
        expected_ids=["KU-0001"],
    )

    assert metrics.recall_at_1 == 0.0
    assert metrics.recall_at_3 == 1.0
    assert metrics.recall_at_5 == 1.0
    assert pytest.approx(metrics.reciprocal_rank) == 1.0 / 3.0
    assert metrics.first_relevant_rank == 3


def test_mean_reciprocal_rank_calculation() -> None:
    rrs = [1.0, 0.5, 0.0, 1.0]
    # Sum: 2.5 / 4 = 0.625
    assert mean_reciprocal_rank(rrs) == 0.625
    assert mean_reciprocal_rank([]) == 0.0


def test_aggregate_metrics_computes_means_correctly() -> None:
    m1 = RetrievalMetrics(recall_at_1=1.0, recall_at_3=1.0, recall_at_5=1.0, reciprocal_rank=1.0)
    m2 = RetrievalMetrics(recall_at_1=0.0, recall_at_3=1.0, recall_at_5=1.0, reciprocal_rank=0.5)
    m3 = RetrievalMetrics(recall_at_1=0.0, recall_at_3=0.0, recall_at_5=0.0, reciprocal_rank=0.0)

    summary = aggregate_metrics([m1, m2, m3])

    assert summary.question_count == 3
    assert summary.mean_recall_at_1 == round(1.0 / 3, 4)
    assert summary.mean_recall_at_3 == round(2.0 / 3, 4)
    assert summary.mean_recall_at_5 == round(2.0 / 3, 4)
    assert summary.mean_reciprocal_rank == round(1.5 / 3, 4)


def test_aggregate_metrics_handles_empty_list() -> None:
    summary = aggregate_metrics([])
    assert summary.question_count == 0
    assert summary.mean_recall_at_1 == 0.0
    assert summary.mean_reciprocal_rank == 0.0
