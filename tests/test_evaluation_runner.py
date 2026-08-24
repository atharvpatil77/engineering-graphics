"""Unit tests for the evaluation runner using mocked/stubbed retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engineering_graphics_ai.evaluation.runner import (
    EvaluationRunResult,
    format_evaluation_report,
    load_gold_questions,
    run_evaluation,
)
from engineering_graphics_ai.evaluation.schema import GoldEvaluationQuestion
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


class StubRetriever:
    """Fast deterministic stub retriever for unit tests without ML model loading."""

    def __init__(self, mapping: dict[str, list[str]] | None = None) -> None:
        self.mapping = mapping or {}

    def search(self, query: str, limit: int = 5) -> list[RetrievedChunk]:
        # Return mapped chunk IDs or dummy IDs
        chunk_ids = self.mapping.get(query, [f"KU-{i:04d}" for i in range(1, limit + 1)])
        return [
            RetrievedChunk(
                id=cid,
                knowledge_type="definition",
                title=f"Title for {cid}",
                content=f"Content for {cid}",
                module_id="M1",
                topic_id="M1-T01",
                source_id="S3-B",
                document_id="doc-test",
                content_unit_id=f"doc-test:page:{idx:03d}",
                page_number=idx,
                score=1.0 - (idx * 0.1),
            )
            for idx, cid in enumerate(chunk_ids[:limit], start=1)
        ]


def _make_sample_gold_question(
    qid: str = "GOLD-001",
    question: str = "What is a point?",
    expected: list[str] | None = None,
) -> GoldEvaluationQuestion:
    return GoldEvaluationQuestion(
        question_id=qid,
        question=question,
        question_type="definition",
        difficulty="easy",
        module_id="M1",
        topic_id="M1-T01",
        expected_knowledge_unit_ids=expected or ["KU-0001"],
        reference_answer="A point is a theoretical location in space.",
    )


def test_load_gold_questions_from_default_file() -> None:
    questions = load_gold_questions()
    assert len(questions) == 30
    assert all(isinstance(q, GoldEvaluationQuestion) for q in questions)


def test_load_gold_questions_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_gold_questions("non_existent_file.jsonl")


def test_run_evaluation_with_stub_retriever() -> None:
    sample_questions = [
        _make_sample_gold_question("GOLD-001", "What is a point?", ["KU-0001"]),
        _make_sample_gold_question("GOLD-002", "What is a line?", ["KU-0003"]),
    ]

    stub = StubRetriever({
        "What is a point?": ["KU-0001", "KU-0002", "KU-0003"],
        "What is a line?": ["KU-0005", "KU-0003", "KU-0001"],
    })

    run_result = run_evaluation(
        retriever=stub,
        gold_questions=sample_questions,
        limit=5,
    )

    assert isinstance(run_result, EvaluationRunResult)
    assert run_result.summary.question_count == 2
    # Q1: hit at rank 1 -> recall@1 = 1.0, RR = 1.0
    # Q2: hit at rank 2 -> recall@1 = 0.0, recall@3 = 1.0, RR = 0.5
    assert run_result.summary.mean_recall_at_1 == 0.5
    assert run_result.summary.mean_recall_at_3 == 1.0
    assert run_result.summary.mean_recall_at_5 == 1.0
    assert run_result.summary.mean_reciprocal_rank == 0.75


def test_run_evaluation_populates_experiment_records() -> None:
    sample = [_make_sample_gold_question()]
    stub = StubRetriever()

    run_result = run_evaluation(
        retriever=stub,
        gold_questions=sample,
    )

    record = run_result.results[0].experiment_record
    assert record.question == "What is a point?"
    assert record.model == "retrieval_only"
    assert record.prompt_version == "1"
    assert record.retrieved_document_count == 5
    assert len(record.retrieved_chunk_ids) == 5
    assert record.rubric_scores is None


def test_run_evaluation_persists_jsonl_output(tmp_path: Path) -> None:
    sample = [
        _make_sample_gold_question("GOLD-001", "Q1", ["KU-0001"]),
        _make_sample_gold_question("GOLD-002", "Q2", ["KU-0002"]),
    ]
    out_file = tmp_path / "results" / "eval.jsonl"
    stub = StubRetriever()

    run_result = run_evaluation(
        retriever=stub,
        gold_questions=sample,
        output_file=out_file,
    )

    assert out_file.is_file()
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        data = json.loads(line)
        assert "experiment_id" in data
        assert "retrieved_chunk_ids" in data


def test_format_evaluation_report_generates_readable_summary() -> None:
    sample = [_make_sample_gold_question()]
    stub = StubRetriever({"What is a point?": ["KU-0001"]})

    run_result = run_evaluation(retriever=stub, gold_questions=sample)
    report = format_evaluation_report(run_result, verbose=True)

    assert "RETRIEVAL EVALUATION REPORT" in report
    assert "Recall@1" in report
    assert "MRR" in report
    assert "GOLD-001" in report
