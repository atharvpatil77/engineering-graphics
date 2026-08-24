"""Tests for the evaluation schema — RubricScores and ExperimentRecord."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from engineering_graphics_ai.evaluation.schema import ExperimentRecord, RubricScores


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rubric(**overrides) -> RubricScores:
    base = dict(
        correctness=4,
        completeness=4,
        relevance=5,
        hallucination=5,
        procedural_quality=3,
        terminology=4,
        exam_quality=4,
    )
    base.update(overrides)
    return RubricScores(**base)


def _make_record(**overrides) -> ExperimentRecord:
    base = dict(
        experiment_id="exp-001",
        timestamp=datetime(2026, 8, 24, 12, 0, 0, tzinfo=timezone.utc),
        model="mock",
        prompt_version="1",
        dataset_version="0.1.0",
        question="How do I divide a line into equal parts?",
    )
    base.update(overrides)
    return ExperimentRecord(**base)


# ---------------------------------------------------------------------------
# ExperimentRecord — required fields
# ---------------------------------------------------------------------------

def test_experiment_record_creates_with_minimum_required_fields() -> None:
    record = _make_record()

    assert record.experiment_id == "exp-001"
    assert record.model == "mock"
    assert record.prompt_version == "1"
    assert record.dataset_version == "0.1.0"
    assert record.question == "How do I divide a line into equal parts?"


def test_experiment_record_question_must_not_be_empty() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        _make_record(question="")


def test_experiment_record_missing_question_raises() -> None:
    with pytest.raises((ValidationError, TypeError)):
        ExperimentRecord(
            experiment_id="exp-002",
            timestamp=datetime.now(timezone.utc),
            model="mock",
            prompt_version="1",
            dataset_version="0.1.0",
            # question intentionally omitted
        )


# ---------------------------------------------------------------------------
# ExperimentRecord — optional fields default correctly
# ---------------------------------------------------------------------------

def test_experiment_record_optional_fields_default_correctly() -> None:
    record = _make_record()

    assert record.model_version is None
    assert record.answer is None
    assert record.rubric_scores is None
    assert record.retrieved_chunk_ids == []
    assert record.prompt_hash is None
    assert record.retrieved_document_count == 0
    assert record.retrieval_configuration is None


# ---------------------------------------------------------------------------
# ExperimentRecord — full population
# ---------------------------------------------------------------------------

def test_experiment_record_accepts_all_fields() -> None:
    rubric = _make_rubric()
    record = _make_record(
        model="gemini",
        model_version="gemini-2.0-flash",
        answer="To divide a line into equal parts, use an auxiliary line.",
        rubric_scores=rubric,
        retrieved_chunk_ids=["KU-0006", "KU-0007"],
        retrieved_document_count=2,
        prompt_hash="a" * 64,
        prompt_version="1",
        retrieval_configuration={"limit": 5, "embedding_model": "all-MiniLM-L6-v2"},
    )

    assert record.model == "gemini"
    assert record.model_version == "gemini-2.0-flash"
    assert record.answer == "To divide a line into equal parts, use an auxiliary line."
    assert record.rubric_scores is not None
    assert record.rubric_scores.correctness == 4
    assert record.retrieved_chunk_ids == ["KU-0006", "KU-0007"]
    assert record.retrieved_document_count == 2
    assert record.prompt_hash == "a" * 64
    assert record.retrieval_configuration == {"limit": 5, "embedding_model": "all-MiniLM-L6-v2"}


# ---------------------------------------------------------------------------
# ExperimentRecord — existing field constraints preserved
# ---------------------------------------------------------------------------

def test_experiment_record_retrieved_document_count_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        _make_record(retrieved_document_count=-1)


# ---------------------------------------------------------------------------
# RubricScores — preserved from existing tests, extended
# ---------------------------------------------------------------------------

def test_rubric_scores_accepts_all_five_values() -> None:
    for score in range(1, 6):
        rubric = RubricScores(
            correctness=score,
            completeness=score,
            relevance=score,
            hallucination=score,
            procedural_quality=score,
            terminology=score,
            exam_quality=score,
        )
        assert rubric.correctness == score


def test_rubric_scores_rejects_out_of_range() -> None:
    with pytest.raises(ValidationError):
        _make_rubric(correctness=0)

    with pytest.raises(ValidationError):
        _make_rubric(hallucination=6)


def test_rubric_scores_reviewer_notes_optional() -> None:
    rubric = _make_rubric(reviewer_notes="Procedure steps are correct.")
    assert rubric.reviewer_notes == "Procedure steps are correct."

    rubric_no_notes = _make_rubric()
    assert rubric_no_notes.reviewer_notes is None
