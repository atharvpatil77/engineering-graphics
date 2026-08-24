"""Unit tests for prompt variant experiments."""

from __future__ import annotations

import pytest

from engineering_graphics_ai.evaluation.schema import GoldEvaluationQuestion
from engineering_graphics_ai.rag.generator import FakeLLMProvider
from engineering_graphics_ai.rag.prompt_experiments import (
    PROMPT_VARIANTS,
    build_variant_prompt,
    format_prompt_comparison_report,
    run_prompt_comparison_experiment,
)
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


def _make_sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        id="KU-0001",
        knowledge_type="definition",
        title="Point",
        content="A point is a theoretical location that has neither width nor height.",
        module_id="M1",
        topic_id="M1-T01",
        source_id="S3-B",
        document_id="doc-1",
        content_unit_id="doc-1:page:001",
        page_number=1,
        score=0.9,
    )


def test_prompt_variants_definitions_exist() -> None:
    assert "Variant A (Baseline)" in PROMPT_VARIANTS
    assert "Variant B (Procedural-Focus)" in PROMPT_VARIANTS
    assert "Variant C (Structured-Output)" in PROMPT_VARIANTS
    assert "Variant D (Combined-Conservative)" in PROMPT_VARIANTS


def test_build_variant_prompt_stamps_correct_version() -> None:
    p_a = build_variant_prompt("What is a point?", "Context", "Variant A (Baseline)")
    assert p_a.version == "1"

    p_b = build_variant_prompt("What is a point?", "Context", "Variant B (Procedural-Focus)")
    assert p_b.version == "1-proc"
    assert "Number each step sequentially" in p_b.system_instruction

    p_c = build_variant_prompt("What is a point?", "Context", "Variant C (Structured-Output)")
    assert p_c.version == "1-struct"
    assert "DIRECT ANSWER" in p_c.system_instruction

    p_d = build_variant_prompt("What is a point?", "Context", "Variant D (Combined-Conservative)")
    assert p_d.version == "1-comb"


def test_run_prompt_comparison_with_fake_provider() -> None:
    class StubRetriever:
        def search(self, query: str, limit: int = 5):
            return [_make_sample_chunk()]

    sample_questions = [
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

    provider = FakeLLMProvider("A point is a theoretical location in space.")
    results = run_prompt_comparison_experiment(
        provider=provider,
        retriever=StubRetriever(),
        gold_questions=sample_questions,
        selected_variants=["Variant A (Baseline)", "Variant B (Procedural-Focus)"],
    )

    assert len(results) == 2
    assert results[0].variant_name == "Variant A (Baseline)"
    assert results[0].summary.question_count == 1
    assert results[0].summary.success_rate == 1.0

    report = format_prompt_comparison_report(results)
    assert "CONTROLLED PROMPT EXPERIMENT REPORT" in report
    assert "Variant A (Baseline)" in report
