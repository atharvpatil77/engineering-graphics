"""Unit tests for the Task 14 Gemini Answer-Quality Evaluation Runner.

Tests all runner capabilities offline without requiring real API keys or external services:
1. Benchmark question selection (full 98 & pilot 10)
2. Cache loading and saving
3. Deterministic evaluation integration (FakeLLMProvider)
4. Production retriever construction (Hybrid + CrossEncoder + precision)
5. Diagnostic case classifications (Case 1 through Case 5)
6. Module / Type / Difficulty breakdown calculations
7. Rate limit / fail-safe handling on simulated errors
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from engineering_graphics_ai.evaluation.answer_evaluator import AnswerEvaluationMetrics
from engineering_graphics_ai.evaluation.runner import load_gold_questions
from engineering_graphics_ai.rag.generator import FakeLLMProvider
from scripts.run_gemini_answer_evaluation import (
    DEFAULT_BENCHMARK_FILE,
    PILOT_QUESTION_IDS,
    build_production_retriever,
    classify_end_to_end,
    classify_generation,
    classify_retrieval,
    compute_group_breakdown,
    load_cache,
    run_evaluation_suite,
    save_cache,
)


class TestBenchmarkSelection:
    """Test loading and selecting benchmark questions."""

    def test_load_all_98_questions(self) -> None:
        questions = load_gold_questions(DEFAULT_BENCHMARK_FILE)
        assert len(questions) == 98

    def test_pilot_questions_exist_in_benchmark(self) -> None:
        questions = load_gold_questions(DEFAULT_BENCHMARK_FILE)
        id_set = {q.question_id for q in questions}
        for pid in PILOT_QUESTION_IDS:
            assert pid in id_set, f"Pilot question {pid} missing from benchmark."

    def test_pilot_id_count(self) -> None:
        assert len(PILOT_QUESTION_IDS) == 10
        assert len(set(PILOT_QUESTION_IDS)) == 10


class TestCacheOperations:
    """Test loading and saving evaluation response cache."""

    def test_save_and_load_cache(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "test_cache.json"
        sample_cache = {
            "GOLD-001": {
                "question_id": "GOLD-001",
                "answer": "A point in technical drawing is an exact location.",
                "latency_seconds": 1.25,
            }
        }
        save_cache(cache_file, sample_cache)
        loaded = load_cache(cache_file)
        assert loaded == sample_cache

    def test_load_nonexistent_cache_returns_empty_dict(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "nonexistent.json"
        assert load_cache(cache_file) == {}

    def test_load_corrupt_cache_returns_empty_dict(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "corrupt.json"
        cache_file.write_text("invalid json content", encoding="utf-8")
        assert load_cache(cache_file) == {}


class TestProductionRetrieverConstruction:
    """Test that the production retrieval pipeline is built with CrossEncoder and precision signals."""

    def test_build_production_retriever(self) -> None:
        retriever = build_production_retriever()
        assert retriever.reranker is not None
        assert retriever.precision_signals is True


class TestDiagnosticClassifications:
    """Test the 5 diagnostic case classifications."""

    def test_retrieval_classification_top1(self) -> None:
        r_class, rank = classify_retrieval(["KU-0001", "KU-0002"], ["KU-0001"])
        assert r_class == "RETRIEVAL_SUCCESS"
        assert rank == 1

    def test_retrieval_classification_recoverable(self) -> None:
        r_class, rank = classify_retrieval(["KU-0002", "KU-0001"], ["KU-0001"])
        assert r_class == "RETRIEVAL_RECOVERABLE"
        assert rank == 2

    def test_retrieval_classification_failure(self) -> None:
        r_class, rank = classify_retrieval(["KU-0002", "KU-0003"], ["KU-0001"])
        assert r_class == "RETRIEVAL_FAILURE"
        assert rank is None

    def test_case_1_top1_success(self) -> None:
        metrics = AnswerEvaluationMetrics(
            generation_success=True,
            reference_coverage=0.85,
            groundedness_score=0.80,
            procedural_order_score=1.0,
            citation_score=1.0,
            unsupported_claims_count=0,
            composite_score=0.85,
        )
        gen_class = classify_generation("RETRIEVAL_SUCCESS", metrics)
        e2e_class = classify_end_to_end("RETRIEVAL_SUCCESS", gen_class)
        assert gen_class == "GENERATION_SUCCESS"
        assert e2e_class == "CASE_1_TOP1_SUCCESS"

    def test_case_2_top1_generation_failure(self) -> None:
        metrics = AnswerEvaluationMetrics(
            generation_success=True,
            reference_coverage=0.20,
            groundedness_score=0.30,
            procedural_order_score=1.0,
            citation_score=0.0,
            unsupported_claims_count=10,
            composite_score=0.30,
        )
        gen_class = classify_generation("RETRIEVAL_SUCCESS", metrics)
        e2e_class = classify_end_to_end("RETRIEVAL_SUCCESS", gen_class)
        assert gen_class == "GENERATION_FAILURE_LOW_QUALITY"
        assert e2e_class == "CASE_2_TOP1_GENERATION_FAILURE"

    def test_case_3_recoverable_retrieval_success(self) -> None:
        metrics = AnswerEvaluationMetrics(
            generation_success=True,
            reference_coverage=0.90,
            groundedness_score=0.75,
            procedural_order_score=1.0,
            citation_score=1.0,
            unsupported_claims_count=1,
            composite_score=0.88,
        )
        gen_class = classify_generation("RETRIEVAL_RECOVERABLE", metrics)
        e2e_class = classify_end_to_end("RETRIEVAL_RECOVERABLE", gen_class)
        assert gen_class == "GENERATION_SUCCESS"
        assert e2e_class == "CASE_3_RECOVERABLE_RETRIEVAL_SUCCESS"

    def test_case_5_unrecoverable_retrieval_failure(self) -> None:
        metrics = AnswerEvaluationMetrics(
            generation_success=True,
            reference_coverage=0.30,
            groundedness_score=0.20,
            procedural_order_score=1.0,
            citation_score=0.0,
            unsupported_claims_count=15,
            composite_score=0.25,
        )
        gen_class = classify_generation("RETRIEVAL_FAILURE", metrics)
        e2e_class = classify_end_to_end("RETRIEVAL_FAILURE", gen_class)
        assert gen_class == "UNRECOVERABLE_RETRIEVAL_DEFICIT"
        assert e2e_class == "CASE_5_UNRECOVERABLE_RETRIEVAL_FAILURE"


class TestBreakdownComputations:
    """Test group aggregation computation for module/type/difficulty."""

    def test_compute_group_breakdown(self) -> None:
        sample_results = [
            {
                "module_id": "M1",
                "retrieval_metrics": {"recall_at_1": 1.0, "recall_at_5": 1.0, "reciprocal_rank": 1.0},
                "answer_metrics": {
                    "reference_coverage": 0.90,
                    "groundedness_score": 0.80,
                    "procedural_order_score": 1.0,
                    "citation_score": 1.0,
                    "composite_score": 0.90,
                },
                "generation_classification": "GENERATION_SUCCESS",
            },
            {
                "module_id": "M1",
                "retrieval_metrics": {"recall_at_1": 0.0, "recall_at_5": 1.0, "reciprocal_rank": 0.5},
                "answer_metrics": {
                    "reference_coverage": 0.80,
                    "groundedness_score": 0.70,
                    "procedural_order_score": 1.0,
                    "citation_score": 1.0,
                    "composite_score": 0.80,
                },
                "generation_classification": "GENERATION_SUCCESS",
            },
        ]
        breakdown = compute_group_breakdown(sample_results, "module_id")
        assert "M1" in breakdown
        assert breakdown["M1"]["count"] == 2
        assert breakdown["M1"]["recall_at_1"] == 0.5
        assert breakdown["M1"]["recall_at_5"] == 1.0
        assert breakdown["M1"]["mrr"] == 0.75
        assert breakdown["M1"]["mean_composite"] == 0.85
        assert breakdown["M1"]["success_rate"] == 1.0


class TestEvaluationExecutionWithMock:
    """Test evaluation pipeline execution using FakeLLMProvider."""

    def test_run_evaluation_suite_mock(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "eval_cache.json"
        all_q = load_gold_questions(DEFAULT_BENCHMARK_FILE)
        selected = [q for q in all_q if q.question_id in PILOT_QUESTION_IDS[:2]]

        provider = FakeLLMProvider(
            response="A point in technical drawing is a theoretical location that has neither width, height, nor depth."
        )

        results, summary = run_evaluation_suite(
            provider=provider,
            questions=selected,
            cache_file=cache_file,
            request_delay=0.0,
        )

        assert len(results) == 2
        assert summary["evaluated_count"] == 2
        assert summary["api_calls_made"] == 2
        assert summary["served_from_cache"] == 0
        assert "breakdown_by_module" in summary

        # Verify cache was populated
        cache = load_cache(cache_file)
        assert len(cache) == 2

        # Second run should serve from cache
        results2, summary2 = run_evaluation_suite(
            provider=provider,
            questions=selected,
            cache_file=cache_file,
            request_delay=0.0,
        )
        assert summary2["served_from_cache"] == 2
        assert summary2["api_calls_made"] == 0

    def test_failsafe_stops_on_429_quota_error(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "failsafe_cache.json"
        all_q = load_gold_questions(DEFAULT_BENCHMARK_FILE)
        selected = [q for q in all_q if q.question_id in PILOT_QUESTION_IDS[:3]]

        # Mock provider that raises HTTP 429 quota error on 2nd call
        provider = MagicMock()
        provider.generate.side_effect = [
            "Grounded answer 1",
            RuntimeError("Gemini API returned HTTP 429: RESOURCE_EXHAUSTED quota exceeded"),
            "Grounded answer 3",
        ]

        results, summary = run_evaluation_suite(
            provider=provider,
            questions=selected,
            cache_file=cache_file,
            request_delay=0.0,
        )

        # First question succeeded, 2nd triggered fail-safe and broke out
        assert len(results) == 1
        assert summary["evaluated_count"] == 1
        assert summary["api_calls_made"] == 1

        # Cached answer for 1st question was preserved
        cache = load_cache(cache_file)
        assert len(cache) == 1
        assert PILOT_QUESTION_IDS[0] in cache
