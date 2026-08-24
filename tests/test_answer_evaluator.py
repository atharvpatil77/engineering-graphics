"""Unit tests for deterministic answer quality evaluator."""

from __future__ import annotations

import pytest

from engineering_graphics_ai.evaluation.answer_evaluator import (
    calculate_citation_score,
    calculate_groundedness,
    calculate_procedural_order_score,
    calculate_reference_coverage,
    evaluate_answer,
    run_answer_evaluation,
)
from engineering_graphics_ai.evaluation.schema import GoldEvaluationQuestion
from engineering_graphics_ai.rag.generator import FakeLLMProvider, RAGGenerator
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


def _make_dummy_chunk(cid: str = "KU-0001", page: int = 8) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid,
        knowledge_type="definition",
        title="Point Definition",
        content="A point is a theoretical location that has neither width, height, nor depth.",
        module_id="M1",
        topic_id="M1-T01",
        source_id="S3-B",
        document_id="lecture2-construction",
        content_unit_id="lecture2:page:008",
        page_number=page,
        score=0.95,
        key_concepts=["point", "location", "space"],
        procedure_steps=[],
    )


def test_calculate_reference_coverage_identical_strings() -> None:
    text = "A point is a theoretical location in space with zero dimensions."
    score = calculate_reference_coverage(text, text)
    assert score == 1.0


def test_calculate_reference_coverage_partial_match() -> None:
    ref = "A point has neither width height nor depth and marks an exact location."
    gen = "A point marks an exact location in space."
    score = calculate_reference_coverage(gen, ref)
    assert 0.4 <= score <= 0.9


def test_calculate_reference_coverage_empty_string() -> None:
    assert calculate_reference_coverage("", "Reference answer") == 0.0
    assert calculate_reference_coverage("Generated answer", "") == 0.0


def test_calculate_groundedness_supported_content() -> None:
    chunk = _make_dummy_chunk()
    gen = "A point is a theoretical location in space."
    groundedness, unsupp = calculate_groundedness(gen, [chunk])
    assert groundedness >= 0.8
    assert unsupp <= 1


def test_calculate_groundedness_unsupported_content() -> None:
    chunk = _make_dummy_chunk()
    gen = "Quantum computing uses superposition and entanglement to factor prime polynomials."
    groundedness, unsupp = calculate_groundedness(gen, [chunk])
    assert groundedness <= 0.2
    assert unsupp > 3


def test_calculate_procedural_order_score_ordered_steps() -> None:
    text = "Step 1. Draw line MO. Step 2. Mark equal divisions. Step 3. Draw parallel lines."
    score = calculate_procedural_order_score(text, "1. Draw line MO. 2. Mark divisions.")
    assert score == 1.0


def test_calculate_procedural_order_score_inverted_steps() -> None:
    text = "Step 3. Draw parallel lines. Step 1. Draw line MO. Step 2. Mark equal divisions."
    score = calculate_procedural_order_score(text, "1. Draw line MO. 2. Mark divisions.")
    assert score < 1.0


def test_calculate_citation_score_valid_and_invalid_pages() -> None:
    chunks = [_make_dummy_chunk(page=8), _make_dummy_chunk(page=9)]

    # Cites valid page 8
    assert calculate_citation_score("As shown on page 8, a point is...", chunks) == 1.0

    # Cites valid page 8 and invalid page 99
    score = calculate_citation_score("See page 8 and page 99 for details.", chunks)
    assert score == 0.5

    # No citation -> neutral 1.0
    assert calculate_citation_score("A point has zero dimensions.", chunks) == 1.0


def test_evaluate_answer_empty_returns_zeroes() -> None:
    metrics = evaluate_answer("", "Reference answer", [_make_dummy_chunk()])
    assert metrics.generation_success is False
    assert metrics.composite_score == 0.0


def test_run_answer_evaluation_with_fake_provider(tmp_path) -> None:
    class StubRetriever:
        def search(self, query: str, limit: int = 5):
            return [_make_dummy_chunk()]

    provider = FakeLLMProvider("A point is a theoretical location that has neither width nor height.")
    generator = RAGGenerator(retriever=StubRetriever(), provider=provider)

    sample = [
        GoldEvaluationQuestion(
            question_id="GOLD-001",
            question="What is a point?",
            question_type="definition",
            difficulty="easy",
            module_id="M1",
            topic_id="M1-T01",
            expected_knowledge_unit_ids=["KU-0001"],
            reference_answer="A point is a theoretical location that has neither width, height, nor depth.",
        )
    ]

    out_file = tmp_path / "answer_eval.jsonl"
    summary, results = run_answer_evaluation(
        generator=generator,
        gold_questions=sample,
        output_file=out_file,
    )

    assert summary.question_count == 1
    assert summary.success_rate == 1.0
    assert summary.mean_composite_score > 0.7
    assert out_file.is_file()
