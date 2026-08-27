"""Tests validating the 98-question master gold benchmark and 13-question Bhatt benchmark."""

import json
from pathlib import Path
import pytest

from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeUnit
from engineering_graphics_ai.evaluation.schema import GoldEvaluationQuestion
from engineering_graphics_ai.taxonomy import Difficulty, QuestionType

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MASTER_98_FILE = PROJECT_ROOT / "data" / "evaluation" / "gold_questions_98.jsonl"
BHATT_13_FILE = PROJECT_ROOT / "data" / "evaluation" / "bhatt_gold_questions.jsonl"
AUDIT_FILE = PROJECT_ROOT / "data" / "evaluation" / "gold_ground_truth_audit.json"
KNOWLEDGE_ROOT = PROJECT_ROOT / "data" / "knowledge"


def _load_all_knowledge_unit_ids() -> set[str]:
    ku_ids: set[str] = set()
    for path in KNOWLEDGE_ROOT.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ku = KnowledgeUnit.model_validate(json.loads(line))
                ku_ids.add(ku.id)
    return ku_ids


def test_master_98_benchmark_file_and_count():
    assert MASTER_98_FILE.exists()
    questions = []
    for line in MASTER_98_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            questions.append(GoldEvaluationQuestion.model_validate(raw))
    assert len(questions) == 98
    ids = [q.question_id for q in questions]
    assert len(ids) == len(set(ids))


def test_bhatt_13_benchmark_file_and_count():
    assert BHATT_13_FILE.exists()
    questions = []
    for line in BHATT_13_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            questions.append(GoldEvaluationQuestion.model_validate(raw))
    assert len(questions) == 13
    ids = [q.question_id for q in questions]
    assert len(ids) == len(set(ids))
    assert ids == [f"GOLD-{i:03d}" for i in range(86, 99)]


def test_all_master_expected_kus_exist():
    known_ku_ids = _load_all_knowledge_unit_ids()
    assert len(known_ku_ids) == 141

    for line in MASTER_98_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            raw = json.loads(line)
            q = GoldEvaluationQuestion.model_validate(raw)
            for ku_id in q.expected_knowledge_unit_ids:
                assert ku_id in known_ku_ids, f"Unknown KU {ku_id} in {q.question_id}"


def test_audit_manifest_exists_and_valid():
    assert AUDIT_FILE.exists()
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    assert audit["total_questions_audited"] == 85
    assert audit["corrections_applied_count"] == 2
    assert {c["question_id"] for c in audit["corrections"]} == {"GOLD-042", "GOLD-057"}
