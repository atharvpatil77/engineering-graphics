"""Evaluation contracts, rubric definitions, benchmark schemas, and metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from engineering_graphics_ai.evaluation.metrics import (
    EvaluationSummary,
    RetrievalMetrics,
    aggregate_metrics,
    calculate_retrieval_metrics,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from engineering_graphics_ai.evaluation.schema import (
    ExperimentRecord,
    GoldEvaluationQuestion,
    GoldQuestion,
    RubricScores,
)

if TYPE_CHECKING:
    from engineering_graphics_ai.evaluation.runner import (
        EvaluationRunResult,
        QuestionEvaluationResult,
        format_evaluation_report,
        load_gold_questions,
        run_evaluation,
    )


def __getattr__(name: str):
    """Lazy import runner functions to avoid runpy circular warnings on -m execution."""
    if name in {
        "EvaluationRunResult",
        "QuestionEvaluationResult",
        "format_evaluation_report",
        "load_gold_questions",
        "run_evaluation",
    }:
        import engineering_graphics_ai.evaluation.runner as runner
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EvaluationRunResult",
    "EvaluationSummary",
    "ExperimentRecord",
    "GoldEvaluationQuestion",
    "GoldQuestion",
    "QuestionEvaluationResult",
    "RetrievalMetrics",
    "RubricScores",
    "aggregate_metrics",
    "calculate_retrieval_metrics",
    "format_evaluation_report",
    "load_gold_questions",
    "mean_reciprocal_rank",
    "recall_at_k",
    "reciprocal_rank",
    "run_evaluation",
]
