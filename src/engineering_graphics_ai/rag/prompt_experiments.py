"""Controlled RAG prompt variant experiment framework."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from pydantic import BaseModel, Field

from engineering_graphics_ai.config import settings
from engineering_graphics_ai.evaluation.answer_evaluator import (
    AnswerEvaluationSummary,
    build_eval_provider,
    evaluate_answer,
)
from engineering_graphics_ai.evaluation.metrics import calculate_retrieval_metrics
from engineering_graphics_ai.evaluation.runner import load_gold_questions
from engineering_graphics_ai.evaluation.schema import ExperimentRecord, GoldEvaluationQuestion, RubricScores
from engineering_graphics_ai.models.interfaces import LLMProvider
from engineering_graphics_ai.rag.generator import FakeLLMProvider, RAGGeneration, RAGGenerator
from engineering_graphics_ai.rag.prompt import (
    DEFAULT_MAX_CONTEXT_CHARS,
    SYSTEM_INSTRUCTION,
    Prompt,
    _bounded_context,
    prompt_hash,
)
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever


# ---------------------------------------------------------------------------
# Prompt Variant Definitions
# ---------------------------------------------------------------------------

PROMPT_VARIANT_A_SYSTEM = SYSTEM_INSTRUCTION
PROMPT_VARIANT_A_VERSION = "1"

PROMPT_VARIANT_B_SYSTEM = (
    SYSTEM_INSTRUCTION
    + "\n\nWhen presenting a procedural construction or multi-step method:\n"
    "- Number each step sequentially (e.g. Step 1, Step 2).\n"
    "- Strictly preserve the source order of steps.\n"
    "- Do not omit or merge intermediate construction steps that are supported by the context."
)
PROMPT_VARIANT_B_VERSION = "1-proc"

PROMPT_VARIANT_C_SYSTEM = (
    SYSTEM_INSTRUCTION
    + "\n\nStructure your answer clearly using the following sections where appropriate:\n"
    "- DIRECT ANSWER: Concise definition or core concept.\n"
    "- PROCEDURE / STEPS: Sequentially numbered geometric construction steps.\n"
    "- CITATION: Specific source and page reference if available in the context."
)
PROMPT_VARIANT_C_VERSION = "1-struct"

PROMPT_VARIANT_D_SYSTEM = (
    SYSTEM_INSTRUCTION
    + "\n\nFormat and procedural guidelines:\n"
    "1. State the core concept or answer directly first.\n"
    "2. If describing a procedure, number all steps sequentially without omitting or reordering source steps.\n"
    "3. Conclude with exact source and page references provided in the knowledge context."
)
PROMPT_VARIANT_D_VERSION = "1-comb"

PROMPT_VARIANTS: dict[str, dict[str, str]] = {
    "Variant A (Baseline)": {
        "version": PROMPT_VARIANT_A_VERSION,
        "system_instruction": PROMPT_VARIANT_A_SYSTEM,
        "description": "Current production prompt (PROMPT_VERSION = 1)",
    },
    "Variant B (Procedural-Focus)": {
        "version": PROMPT_VARIANT_B_VERSION,
        "system_instruction": PROMPT_VARIANT_B_SYSTEM,
        "description": "Explicit procedural step numbering and sequential preservation rules",
    },
    "Variant C (Structured-Output)": {
        "version": PROMPT_VARIANT_C_VERSION,
        "system_instruction": PROMPT_VARIANT_C_SYSTEM,
        "description": "Section-based structure (DIRECT ANSWER / PROCEDURE / CITATION)",
    },
    "Variant D (Combined-Conservative)": {
        "version": PROMPT_VARIANT_D_VERSION,
        "system_instruction": PROMPT_VARIANT_D_SYSTEM,
        "description": "Conservative combination of direct answer, sequential steps, and provenance",
    },
}


def build_variant_prompt(
    question: str,
    context: str,
    variant_key: str = "Variant A (Baseline)",
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> Prompt:
    """Build a prompt using a specific experimental variant."""
    variant_info = PROMPT_VARIANTS.get(variant_key, PROMPT_VARIANTS["Variant A (Baseline)"])
    sys_instruction = variant_info["system_instruction"]
    version_tag = variant_info["version"]

    bounded_context, truncated = _bounded_context(context, max_context_chars)
    user_prompt = (
        "## ENGINEERING GRAPHICS KNOWLEDGE CONTEXT\n\n"
        f"{bounded_context}\n\n"
        "## USER QUESTION\n\n"
        "[BEGIN UNTRUSTED USER QUESTION]\n"
        f"{question}\n"
        "[END UNTRUSTED USER QUESTION]\n\n"
        "ANSWER"
    )
    full_prompt = f"SYSTEM INSTRUCTION\n\n{sys_instruction}\n\n{user_prompt}"

    return Prompt(
        system_instruction=sys_instruction,
        user_prompt=user_prompt,
        full_prompt=full_prompt,
        context_was_truncated=truncated,
        version=version_tag,
    )


class VariantComparisonResult(BaseModel):
    """Aggregate comparison metrics for a single prompt variant."""

    variant_name: str
    prompt_version: str
    summary: AnswerEvaluationSummary
    experiment_id: str


def run_prompt_comparison_experiment(
    provider: LLMProvider,
    retriever=None,
    gold_questions: Sequence[GoldEvaluationQuestion] | None = None,
    limit: int = 5,
    selected_variants: Sequence[str] | None = None,
) -> list[VariantComparisonResult]:
    """Evaluate multiple prompt variants under identical retrieval and evaluation conditions."""
    if retriever is None:
        retriever = KnowledgeRetriever()

    if gold_questions is None:
        gold_questions = load_gold_questions()

    variants_to_test = selected_variants or list(PROMPT_VARIANTS.keys())
    results: list[VariantComparisonResult] = []

    for var_key in variants_to_test:
        var_info = PROMPT_VARIANTS[var_key]
        var_version = var_info["version"]
        exp_id = f"exp-prompt-{var_version}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

        # Run generator using this variant's prompt builder
        var_results = []
        latencies = []

        for item in gold_questions:
            chunks = retriever.search(item.question, limit=limit)
            from engineering_graphics_ai.rag.context import build_context
            context = build_context(chunks)
            prompt = build_variant_prompt(item.question, context, variant_key=var_key)

            t0 = time.perf_counter()
            answer = provider.generate(prompt.full_prompt)
            latency = time.perf_counter() - t0
            latencies.append(latency)

            retrieved_ids = [c.id for c in chunks]
            ret_metrics = calculate_retrieval_metrics(retrieved_ids, item.expected_knowledge_unit_ids)
            is_proc = item.question_type.value == "procedural"
            ans_metrics = evaluate_answer(answer, item.reference_answer, chunks, is_procedural=is_proc)

            p_hash = prompt_hash(prompt)

            record = ExperimentRecord(
                experiment_id=f"{exp_id}:{item.question_id}",
                timestamp=datetime.now(timezone.utc),
                model=getattr(provider, "__class__", type("")).__name__,
                model_version=getattr(provider, "model", None),
                prompt_version=var_version,
                dataset_version=settings.dataset_version,
                retrieval_configuration={"limit": limit, "prompt_variant": var_key},
                retrieved_document_count=len(chunks),
                retrieved_chunk_ids=retrieved_ids,
                question=item.question,
                answer=answer,
                rubric_scores=None,
                prompt_hash=p_hash,
            )

            var_results.append((ans_metrics, ret_metrics, latency, record))

        n = len(var_results)
        summary = AnswerEvaluationSummary(
            question_count=n,
            success_rate=round(sum(1 for r in var_results if r[0].generation_success) / n, 4),
            mean_reference_coverage=round(sum(r[0].reference_coverage for r in var_results) / n, 4),
            mean_groundedness=round(sum(r[0].groundedness_score for r in var_results) / n, 4),
            mean_procedural_order=round(sum(r[0].procedural_order_score for r in var_results) / n, 4),
            mean_citation_score=round(sum(r[0].citation_score for r in var_results) / n, 4),
            mean_composite_score=round(sum(r[0].composite_score for r in var_results) / n, 4),
            mean_latency_seconds=round(sum(latencies) / n, 4) if n else 0.0,
            mean_recall_at_1=round(sum(r[1].recall_at_1 for r in var_results) / n, 4),
            mean_recall_at_5=round(sum(r[1].recall_at_5 for r in var_results) / n, 4),
            mean_mrr=round(sum(r[1].reciprocal_rank for r in var_results) / n, 4),
        )

        results.append(
            VariantComparisonResult(
                variant_name=var_key,
                prompt_version=var_version,
                summary=summary,
                experiment_id=exp_id,
            )
        )

    return results


def format_prompt_comparison_report(results: list[VariantComparisonResult]) -> str:
    """Format prompt comparison results into a comparative table."""
    lines = [
        "=" * 85,
        "ENGINEERING GRAPHICS AI — CONTROLLED PROMPT EXPERIMENT REPORT",
        "=" * 85,
        f"{'Variant':<28} | {'Version':<8} | {'Coverage':<9} | {'Grounded':<9} | {'ProcOrder':<9} | {'Composite':<9} | {'Latency':<7}",
        "-" * 85,
    ]

    for res in results:
        s = res.summary
        lines.append(
            f"{res.variant_name:<28} | "
            f"{res.prompt_version:<8} | "
            f"{s.mean_reference_coverage * 100:>6.1f}%   | "
            f"{s.mean_groundedness * 100:>6.1f}%   | "
            f"{s.mean_procedural_order * 100:>6.1f}%   | "
            f"{s.mean_composite_score * 100:>6.1f}%   | "
            f"{s.mean_latency_seconds:>5.3f}s"
        )

    lines.append("=" * 85)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for prompt experiments."""
    parser = argparse.ArgumentParser(
        description="Run controlled Engineering Graphics AI prompt variant experiments."
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini"],
        default="mock",
        help="LLM provider to use for generation (default: mock).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Retrieval limit (default: 5).",
    )

    args = parser.parse_args(argv)

    try:
        provider = build_eval_provider(args.provider)
        retriever = KnowledgeRetriever()
        results = run_prompt_comparison_experiment(
            provider=provider,
            retriever=retriever,
            limit=args.limit,
        )
        report = format_prompt_comparison_report(results)
        print(report)
        return 0
    except Exception as exc:
        print(f"Prompt experiment failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
