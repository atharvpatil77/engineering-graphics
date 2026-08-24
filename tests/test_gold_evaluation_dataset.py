"""Tests validating the gold evaluation benchmark dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeUnit
from engineering_graphics_ai.evaluation.schema import GoldEvaluationQuestion
from engineering_graphics_ai.taxonomy import Difficulty, QuestionType


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLD_DATASET_FILE = PROJECT_ROOT / "data" / "evaluation" / "gold_questions.jsonl"
KNOWLEDGE_ROOT = PROJECT_ROOT / "data" / "knowledge"


def _load_all_knowledge_unit_ids() -> set[str]:
    """Collect all valid KnowledgeUnit IDs from the current knowledge corpus."""
    ku_ids: set[str] = set()
    for path in KNOWLEDGE_ROOT.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            ku = KnowledgeUnit.model_validate(record)
            ku_ids.add(ku.id)
    return ku_ids


def load_gold_questions() -> list[GoldEvaluationQuestion]:
    """Load and validate all gold questions from the dataset file."""
    assert GOLD_DATASET_FILE.exists(), f"Gold dataset not found: {GOLD_DATASET_FILE}"
    questions: list[GoldEvaluationQuestion] = []
    for line_number, line in enumerate(
        GOLD_DATASET_FILE.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"Invalid JSON at line {line_number} in {GOLD_DATASET_FILE}: {exc}"
            ) from exc
        try:
            questions.append(GoldEvaluationQuestion.model_validate(raw))
        except Exception as exc:
            raise AssertionError(
                f"Invalid GoldEvaluationQuestion at line {line_number}: {exc}"
            ) from exc
    return questions


def test_gold_dataset_file_exists() -> None:
    assert GOLD_DATASET_FILE.is_file()


def test_gold_dataset_contains_approximately_thirty_questions() -> None:
    questions = load_gold_questions()
    assert 25 <= len(questions) <= 35
    assert len(questions) == 30


def test_gold_question_ids_are_unique() -> None:
    questions = load_gold_questions()
    ids = [q.question_id for q in questions]
    assert len(ids) == len(set(ids))


def test_gold_questions_are_non_empty_and_meaningful() -> None:
    questions = load_gold_questions()
    for q in questions:
        assert q.question.strip()
        assert len(q.question) >= 10, f"Question too short: {q.question_id}"
        assert q.reference_answer.strip()
        assert len(q.reference_answer) >= 10, f"Reference answer too short: {q.question_id}"


def test_gold_questions_have_valid_taxonomy_and_types() -> None:
    questions = load_gold_questions()
    valid_types = set(QuestionType)
    valid_difficulties = set(Difficulty)
    for q in questions:
        assert q.question_type in valid_types
        assert q.difficulty in valid_difficulties
        assert q.module_id in {"M1", "M2", "M3", "M4", "M5"}


def test_all_expected_knowledge_units_exist_in_corpus() -> None:
    """Every KnowledgeUnit referenced by a gold question must exist in data/knowledge/."""
    known_ku_ids = _load_all_knowledge_unit_ids()
    assert len(known_ku_ids) >= 50, f"Expected at least 50 KUs in corpus, found {len(known_ku_ids)}"

    questions = load_gold_questions()
    for q in questions:
        assert len(q.expected_knowledge_unit_ids) >= 1
        for ku_id in q.expected_knowledge_unit_ids:
            assert ku_id in known_ku_ids, (
                f"Question {q.question_id} references non-existent KnowledgeUnit {ku_id}"
            )


def test_gold_dataset_covers_required_categories() -> None:
    """Verify diversity across question types and difficulty levels."""
    questions = load_gold_questions()
    types = {q.question_type for q in questions}
    difficulties = {q.difficulty for q in questions}

    # Must cover definitions, concepts, procedures, exam/application
    assert QuestionType.DEFINITION in types
    assert QuestionType.CONCEPTUAL in types
    assert QuestionType.PROCEDURAL in types
    assert QuestionType.EXAM in types

    # Must cover all difficulty levels
    assert Difficulty.EASY in difficulties
    assert Difficulty.MEDIUM in difficulties
    assert Difficulty.HARD in difficulties


def test_gold_dataset_covers_both_available_modules() -> None:
    """Since our 50 KUs come from Lecture 2 (M1) and Lecture 10 (M4), questions must span both."""
    questions = load_gold_questions()
    modules = {q.module_id for q in questions}
    assert "M1" in modules
    assert "M4" in modules
