"""Task 14 — Gemini Answer-Quality Evaluation Runner (Full 98-Question & Pilot).

Executes grounded answer generation using the production hybrid retrieval pipeline
and evaluates generated answers using deterministic metrics and failure classification.
Supports full 98-question evaluation, subset filtering, immediate response caching,
rate-limit pacing, and fail-safe stops.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Ensure src/ is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from engineering_graphics_ai.config import settings
from engineering_graphics_ai.evaluation.answer_evaluator import (
    AnswerEvaluationMetrics,
    evaluate_answer,
)
from engineering_graphics_ai.evaluation.metrics import calculate_retrieval_metrics
from engineering_graphics_ai.evaluation.runner import load_gold_questions
from engineering_graphics_ai.evaluation.schema import (
    ExperimentRecord,
    GoldEvaluationQuestion,
    RubricScores,
)
from engineering_graphics_ai.models.gemini import ConfigurationError, GeminiProvider, LLMProviderError
from engineering_graphics_ai.models.interfaces import LLMProvider
from engineering_graphics_ai.rag.context import build_context
from engineering_graphics_ai.rag.generator import FakeLLMProvider
from engineering_graphics_ai.rag.prompt import PROMPT_VERSION, build_prompt, prompt_hash
from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker

DEFAULT_BENCHMARK_FILE = PROJECT_ROOT / "data" / "evaluation" / "gold_questions_98.jsonl"
DEFAULT_CACHE_FILE = PROJECT_ROOT / "data" / "evaluation" / "task14_answer_cache.json"
DEFAULT_FULL_RESULTS_FILE = PROJECT_ROOT / "data" / "evaluation" / "task14_full_results.json"
DEFAULT_FULL_REPORT_FILE = PROJECT_ROOT / "data" / "evaluation" / "task14_full_report.md"

PILOT_QUESTION_IDS: list[str] = [
    "GOLD-001",
    "GOLD-009",
    "GOLD-013",
    "GOLD-025",
    "GOLD-035",
    "GOLD-049",
    "GOLD-060",
    "GOLD-075",
    "GOLD-085",
    "GOLD-095",
]


def load_cache(cache_file: Path | str) -> dict[str, dict[str, Any]]:
    """Load existing cached generations if available."""
    path = Path(cache_file)
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache_file: Path | str, cache: dict[str, dict[str, Any]]) -> None:
    """Save cached generations to disk immediately."""
    path = Path(cache_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def build_production_retriever() -> HybridKnowledgeRetriever:
    """Instantiate the exact production retrieval pipeline."""
    reranker = CrossEncoderReranker()
    return HybridKnowledgeRetriever(
        reranker=reranker,
        precision_signals=True,
    )


def classify_retrieval(
    retrieved_chunk_ids: list[str],
    expected_ku_ids: list[str],
) -> tuple[str, int | None]:
    """Classify retrieval into RETRIEVAL_SUCCESS, RETRIEVAL_RECOVERABLE, or RETRIEVAL_FAILURE."""
    if not retrieved_chunk_ids:
        return "RETRIEVAL_FAILURE", None

    rank = None
    for idx, cid in enumerate(retrieved_chunk_ids, start=1):
        if cid in expected_ku_ids:
            rank = idx
            break

    if rank == 1:
        return "RETRIEVAL_SUCCESS", 1
    elif rank is not None and rank <= 5:
        return "RETRIEVAL_RECOVERABLE", rank
    else:
        return "RETRIEVAL_FAILURE", None


def classify_generation(
    retrieval_class: str,
    metrics: AnswerEvaluationMetrics,
) -> str:
    """Classify generation quality independently from retrieval rank."""
    if not metrics.generation_success:
        return "GENERATION_FAILURE_EMPTY"

    is_acceptable = metrics.composite_score >= 0.60 and metrics.reference_coverage >= 0.40

    if is_acceptable:
        return "GENERATION_SUCCESS"

    if retrieval_class == "RETRIEVAL_FAILURE":
        return "UNRECOVERABLE_RETRIEVAL_DEFICIT"

    return "GENERATION_FAILURE_LOW_QUALITY"


def classify_end_to_end(
    retrieval_class: str,
    gen_class: str,
) -> str:
    """Classify end-to-end outcome into one of 5 distinct diagnostic cases."""
    if retrieval_class == "RETRIEVAL_SUCCESS":
        if gen_class == "GENERATION_SUCCESS":
            return "CASE_1_TOP1_SUCCESS"
        else:
            return "CASE_2_TOP1_GENERATION_FAILURE"
    elif retrieval_class == "RETRIEVAL_RECOVERABLE":
        if gen_class == "GENERATION_SUCCESS":
            return "CASE_3_RECOVERABLE_RETRIEVAL_SUCCESS"
        else:
            return "CASE_4_RECOVERABLE_GENERATION_FAILURE"
    else:
        return "CASE_5_UNRECOVERABLE_RETRIEVAL_FAILURE"


def compute_group_breakdown(
    results: list[dict[str, Any]],
    group_key: str,
) -> dict[str, dict[str, Any]]:
    """Compute aggregate retrieval and generation metrics grouped by a specific field."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        val = str(r.get(group_key, "unknown"))
        groups[val].append(r)

    breakdown: dict[str, dict[str, Any]] = {}
    for gname, items in sorted(groups.items()):
        n = len(items)
        breakdown[gname] = {
            "count": n,
            "recall_at_1": round(sum(it["retrieval_metrics"]["recall_at_1"] for it in items) / n, 4),
            "recall_at_5": round(sum(it["retrieval_metrics"]["recall_at_5"] for it in items) / n, 4),
            "mrr": round(sum(it["retrieval_metrics"]["reciprocal_rank"] for it in items) / n, 4),
            "mean_coverage": round(sum(it["answer_metrics"]["reference_coverage"] for it in items) / n, 4),
            "mean_groundedness": round(sum(it["answer_metrics"]["groundedness_score"] for it in items) / n, 4),
            "mean_procedural": round(sum(it["answer_metrics"]["procedural_order_score"] for it in items) / n, 4),
            "mean_citation": round(sum(it["answer_metrics"]["citation_score"] for it in items) / n, 4),
            "mean_composite": round(sum(it["answer_metrics"]["composite_score"] for it in items) / n, 4),
            "success_rate": round(sum(1 for it in items if it["generation_classification"] == "GENERATION_SUCCESS") / n, 4),
        }
    return breakdown


def run_evaluation_suite(
    provider: LLMProvider,
    questions: Sequence[GoldEvaluationQuestion],
    cache_file: Path | str = DEFAULT_CACHE_FILE,
    request_delay: float = 4.0,
    limit: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute full evaluation over questions with caching, rate limiting, and metrics calculation."""
    retriever = build_production_retriever()
    cache = load_cache(cache_file)

    model_name = getattr(provider, "model", getattr(provider, "__class__", type("")).__name__)
    results: list[dict[str, Any]] = []
    api_calls_made = 0
    served_from_cache = 0

    for idx, item in enumerate(questions, start=1):
        qid = item.question_id
        is_cached = qid in cache and cache[qid].get("answer") is not None

        # 1. Production retrieval
        t_ret0 = time.perf_counter()
        chunks = retriever.search(item.question, limit=limit)
        t_ret = round(time.perf_counter() - t_ret0, 4)

        retrieved_ids = [c.id for c in chunks]
        ret_metrics = calculate_retrieval_metrics(retrieved_ids, item.expected_knowledge_unit_ids)

        retrieval_class, exp_rank = classify_retrieval(retrieved_ids, item.expected_knowledge_unit_ids)

        # 2. Production context and prompt
        context = build_context(chunks)
        prompt_obj = build_prompt(item.question, context)
        p_hash = prompt_hash(prompt_obj)

        # 3. Generation (from cache or API)
        gen_answer = ""
        latency = 0.0

        if is_cached:
            gen_answer = cache[qid]["answer"]
            latency = cache[qid].get("latency_seconds", 0.0)
            served_from_cache += 1
            print(f"[{idx}/{len(questions)}] {qid}: Serving from CACHE (exp rank: {exp_rank or 'None'}).")
        else:
            print(f"[{idx}/{len(questions)}] {qid}: Calling Gemini API ({model_name})... (exp rank: {exp_rank or 'None'})")
            t_gen0 = time.perf_counter()
            try:
                gen_answer = provider.generate(prompt_obj.full_prompt)
                latency = round(time.perf_counter() - t_gen0, 4)
                api_calls_made += 1

                # Cache immediately
                cache[qid] = {
                    "question_id": qid,
                    "question": item.question,
                    "model": str(model_name),
                    "prompt_hash": p_hash,
                    "retrieved_chunk_ids": retrieved_ids,
                    "answer": gen_answer,
                    "latency_seconds": latency,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                save_cache(cache_file, cache)

                # Rate limiting delay if more calls to make
                if idx < len(questions) and request_delay > 0:
                    time.sleep(request_delay)

            except Exception as exc:
                err_msg = str(exc)
                print(f"\n[FAIL-SAFE TRIGGERED] API call failed on {qid}: {err_msg}", file=sys.stderr)
                if any(kw in err_msg.lower() for kw in ["429", "quota", "exhausted", "resource", "rate"]):
                    print("[FAIL-SAFE] Rate limit or quota hit. Stopping execution gracefully.", file=sys.stderr)
                    break
                raise

        # 4. Deterministic evaluation
        is_proc = item.question_type.value == "procedural"
        ans_metrics = evaluate_answer(
            generated_answer=gen_answer,
            reference_answer=item.reference_answer,
            retrieved_chunks=chunks,
            is_procedural=is_proc,
        )

        gen_class = classify_generation(retrieval_class, ans_metrics)
        e2e_class = classify_end_to_end(retrieval_class, gen_class)

        # 7-dimension rubric structure
        rubric = RubricScores(
            correctness=max(1, min(5, round(ans_metrics.composite_score * 5))),
            completeness=max(1, min(5, round(ans_metrics.reference_coverage * 5))),
            relevance=max(1, min(5, round(ret_metrics.recall_at_1 * 4 + 1))),
            hallucination=max(1, min(5, round(ans_metrics.groundedness_score * 5))),
            procedural_quality=max(1, min(5, round(ans_metrics.procedural_order_score * 5))),
            terminology=max(1, min(5, round(ans_metrics.reference_coverage * 5))),
            exam_quality=max(1, min(5, round(ans_metrics.composite_score * 5))),
            reviewer_notes=f"Auto-evaluation ({retrieval_class} | {gen_class} | {e2e_class})",
        )

        record = ExperimentRecord(
            experiment_id=f"task14-eval:{qid}",
            timestamp=datetime.now(timezone.utc),
            model="gemini",
            model_version=str(model_name),
            prompt_version=PROMPT_VERSION,
            dataset_version=settings.dataset_version,
            retrieval_configuration={
                "pipeline": "HybridKnowledgeRetriever+CrossEncoder+PrecisionSignals",
                "limit": limit,
            },
            retrieved_document_count=len(chunks),
            retrieved_chunk_ids=retrieved_ids,
            question=item.question,
            answer=gen_answer,
            rubric_scores=rubric,
            prompt_hash=p_hash,
        )

        result_entry = {
            "question_id": qid,
            "question": item.question,
            "question_type": item.question_type.value,
            "difficulty": item.difficulty.value,
            "module_id": item.module_id,
            "topic_id": item.topic_id,
            "expected_knowledge_unit_ids": item.expected_knowledge_unit_ids,
            "retrieved_chunk_ids": retrieved_ids,
            "expected_ku_rank": exp_rank,
            "top1_correct": bool(retrieved_ids and retrieved_ids[0] in item.expected_knowledge_unit_ids),
            "top5_contains_expected": bool(exp_rank is not None and exp_rank <= 5),
            "generated_answer": gen_answer,
            "reference_answer": item.reference_answer,
            "retrieval_metrics": ret_metrics.model_dump(),
            "answer_metrics": ans_metrics.model_dump(),
            "rubric_scores": rubric.model_dump(),
            "retrieval_classification": retrieval_class,
            "generation_classification": gen_class,
            "end_to_end_classification": e2e_class,
            "latency_seconds": latency,
            "experiment_record": record.model_dump(mode="json"),
        }
        results.append(result_entry)

    # Aggregate summary
    n = len(results)
    top1_success_count = sum(1 for r in results if r["top1_correct"])
    top5_success_count = sum(1 for r in results if r["top5_contains_expected"])
    top1_acceptable_count = sum(1 for r in results if r["end_to_end_classification"] == "CASE_1_TOP1_SUCCESS")
    top5_recoverable_acceptable_count = sum(1 for r in results if r["end_to_end_classification"] == "CASE_3_RECOVERABLE_RETRIEVAL_SUCCESS")
    true_gen_failures = sum(1 for r in results if r["end_to_end_classification"] in ("CASE_2_TOP1_GENERATION_FAILURE", "CASE_4_RECOVERABLE_GENERATION_FAILURE"))
    unrecov_ret_failures = sum(1 for r in results if r["end_to_end_classification"] == "CASE_5_UNRECOVERABLE_RETRIEVAL_FAILURE")

    summary = {
        "benchmark_question_count": len(questions),
        "evaluated_count": n,
        "api_calls_made": api_calls_made,
        "served_from_cache": served_from_cache,
        "model": str(model_name),
        # Retrieval Metrics
        "mean_recall_at_1": round(sum(r["retrieval_metrics"]["recall_at_1"] for r in results) / n, 4) if n else 0.0,
        "mean_recall_at_3": round(sum(r["retrieval_metrics"]["recall_at_3"] for r in results) / n, 4) if n else 0.0,
        "mean_recall_at_5": round(sum(r["retrieval_metrics"]["recall_at_5"] for r in results) / n, 4) if n else 0.0,
        "mean_mrr": round(sum(r["retrieval_metrics"]["reciprocal_rank"] for r in results) / n, 4) if n else 0.0,
        # Generation Metrics
        "mean_reference_coverage": round(sum(r["answer_metrics"]["reference_coverage"] for r in results) / n, 4) if n else 0.0,
        "mean_groundedness_score": round(sum(r["answer_metrics"]["groundedness_score"] for r in results) / n, 4) if n else 0.0,
        "mean_procedural_order_score": round(sum(r["answer_metrics"]["procedural_order_score"] for r in results) / n, 4) if n else 0.0,
        "mean_citation_score": round(sum(r["answer_metrics"]["citation_score"] for r in results) / n, 4) if n else 0.0,
        "mean_composite_score": round(sum(r["answer_metrics"]["composite_score"] for r in results) / n, 4) if n else 0.0,
        "mean_latency_seconds": round(sum(r["latency_seconds"] for r in results) / n, 4) if n else 0.0,
        # End-to-end Counts
        "top1_retrieval_success_count": top1_success_count,
        "top5_retrieval_success_count": top5_success_count,
        "top1_acceptable_answers": top1_acceptable_count,
        "top5_recoverable_acceptable_answers": top5_recoverable_acceptable_count,
        "total_acceptable_answers": top1_acceptable_count + top5_recoverable_acceptable_count,
        "true_generation_failures": true_gen_failures,
        "unrecoverable_retrieval_failures": unrecov_ret_failures,
        # Classification Counts
        "case_1_top1_success_count": sum(1 for r in results if r["end_to_end_classification"] == "CASE_1_TOP1_SUCCESS"),
        "case_2_top1_gen_fail_count": sum(1 for r in results if r["end_to_end_classification"] == "CASE_2_TOP1_GENERATION_FAILURE"),
        "case_3_recov_ret_success_count": sum(1 for r in results if r["end_to_end_classification"] == "CASE_3_RECOVERABLE_RETRIEVAL_SUCCESS"),
        "case_4_recov_gen_fail_count": sum(1 for r in results if r["end_to_end_classification"] == "CASE_4_RECOVERABLE_GENERATION_FAILURE"),
        "case_5_unrecov_ret_fail_count": sum(1 for r in results if r["end_to_end_classification"] == "CASE_5_UNRECOVERABLE_RETRIEVAL_FAILURE"),
        # Breakdown dictionaries
        "breakdown_by_module": compute_group_breakdown(results, "module_id"),
        "breakdown_by_question_type": compute_group_breakdown(results, "question_type"),
        "breakdown_by_difficulty": compute_group_breakdown(results, "difficulty"),
    }

    return results, summary


def generate_markdown_report(results: list[dict[str, Any]], summary: dict[str, Any], title: str = "TASK 14 — FULL 98-QUESTION GEMINI ANSWER-QUALITY EVALUATION REPORT") -> str:
    """Format evaluation results into a comprehensive Markdown report."""
    lines = [
        f"# {title}",
        "",
        f"- **Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Model:** `{summary['model']}`",
        "- **Retrieval Pipeline:** `HybridKnowledgeRetriever(reranker=CrossEncoderReranker(), precision_signals=True)`",
        f"- **Questions Evaluated:** {summary['evaluated_count']} / {summary['benchmark_question_count']}",
        f"- **API Calls Made:** {summary['api_calls_made']} (Served from Cache: {summary['served_from_cache']})",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        "### A. Retrieval Performance",
        "| Metric | Score | Percentage |",
        "|:---|:---:|:---:|",
        f"| **Recall@1** | `{summary['mean_recall_at_1']:.4f}` | **{summary['mean_recall_at_1'] * 100:.2f}%** |",
        f"| **Recall@3** | `{summary['mean_recall_at_3']:.4f}` | **{summary['mean_recall_at_3'] * 100:.2f}%** |",
        f"| **Recall@5** | `{summary['mean_recall_at_5']:.4f}` | **{summary['mean_recall_at_5'] * 100:.2f}%** |",
        f"| **Mean Reciprocal Rank (MRR)** | `{summary['mean_mrr']:.4f}` | - |",
        "",
        "### B. Generation Quality (Deterministic Rubrics)",
        "| Metric | Mean Score | Percentage |",
        "|:---|:---:|:---:|",
        f"| **Reference Coverage** | `{summary['mean_reference_coverage']:.4f}` | **{summary['mean_reference_coverage'] * 100:.2f}%** |",
        f"| **Groundedness Score** | `{summary['mean_groundedness_score']:.4f}` | **{summary['mean_groundedness_score'] * 100:.2f}%** |",
        f"| **Procedural Order Score** | `{summary['mean_procedural_order_score']:.4f}` | **{summary['mean_procedural_order_score'] * 100:.2f}%** |",
        f"| **Citation Score** | `{summary['mean_citation_score']:.4f}` | **{summary['mean_citation_score'] * 100:.2f}%** |",
        f"| **Composite Quality Score** | `{summary['mean_composite_score']:.4f}` | **{summary['mean_composite_score'] * 100:.2f}%** |",
        "",
        "### C. End-to-End Diagnostic Distribution",
        f"- **Case 1: Top-1 Retrieval + High Quality Generation:** `{summary['case_1_top1_success_count']}` / {summary['evaluated_count']} ({summary['case_1_top1_success_count']/summary['evaluated_count']*100:.1f}%)",
        f"- **Case 2: Top-1 Retrieval + Generation Failure:** `{summary['case_2_top1_gen_fail_count']}` / {summary['evaluated_count']}",
        f"- **Case 3: Top-2..5 Retrieval + Successful LLM Recovery:** `{summary['case_3_recov_ret_success_count']}` / {summary['evaluated_count']} ({summary['case_3_recov_ret_success_count']/summary['evaluated_count']*100:.1f}%)",
        f"- **Case 4: Top-2..5 Retrieval + Generation Failure:** `{summary['case_4_recov_gen_fail_count']}` / {summary['evaluated_count']}",
        f"- **Case 5: Unrecoverable Retrieval Failure (Absent from Top-5):** `{summary['case_5_unrecov_ret_fail_count']}` / {summary['evaluated_count']}",
        "",
        f"**Total Acceptable Answers Produced:** **{summary['total_acceptable_answers']} / {summary['evaluated_count']} ({summary['total_acceptable_answers']/summary['evaluated_count']*100:.1f}%)**",
        "",
        "---",
        "",
        "## 2. Breakdown by Module",
        "",
        "| Module | Count | Recall@1 | Recall@5 | MRR | Coverage | Groundedness | Composite | Pass Rate |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for mod, data in summary["breakdown_by_module"].items():
        lines.append(
            f"| **{mod}** | {data['count']} | {data['recall_at_1']*100:.1f}% | {data['recall_at_5']*100:.1f}% | "
            f"{data['mrr']:.4f} | {data['mean_coverage']*100:.1f}% | {data['mean_groundedness']*100:.1f}% | "
            f"**{data['mean_composite']*100:.1f}%** | **{data['success_rate']*100:.1f}%** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Breakdown by Question Type",
        "",
        "| Question Type | Count | Recall@1 | Recall@5 | MRR | Coverage | Groundedness | Composite | Pass Rate |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])

    for qtype, data in summary["breakdown_by_question_type"].items():
        lines.append(
            f"| **{qtype}** | {data['count']} | {data['recall_at_1']*100:.1f}% | {data['recall_at_5']*100:.1f}% | "
            f"{data['mrr']:.4f} | {data['mean_coverage']*100:.1f}% | {data['mean_groundedness']*100:.1f}% | "
            f"**{data['mean_composite']*100:.1f}%** | **{data['success_rate']*100:.1f}%** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Breakdown by Difficulty",
        "",
        "| Difficulty | Count | Recall@1 | Recall@5 | MRR | Coverage | Groundedness | Composite | Pass Rate |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ])

    for diff, data in summary["breakdown_by_difficulty"].items():
        lines.append(
            f"| **{diff}** | {data['count']} | {data['recall_at_1']*100:.1f}% | {data['recall_at_5']*100:.1f}% | "
            f"{data['mrr']:.4f} | {data['mean_coverage']*100:.1f}% | {data['mean_groundedness']*100:.1f}% | "
            f"**{data['mean_composite']*100:.1f}%** | **{data['success_rate']*100:.1f}%** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Complete Per-Question Results Table",
        "",
        "| ID | Type | Mod | Expected KU | Retrieved Top-1 | Rank | Top-1 | Cov | Grd | Proc | Cite | Comp | Diagnostic Classification |",
        "|:---|:---|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ])

    for r in results:
        top1 = r["retrieved_chunk_ids"][0] if r["retrieved_chunk_ids"] else "None"
        m = r["answer_metrics"]
        top1_sym = "YES" if r["top1_correct"] else "NO"
        rank_str = str(r["expected_ku_rank"]) if r["expected_ku_rank"] else "-"
        lines.append(
            f"| `{r['question_id']}` | {r['question_type']} | {r['module_id']} | `{r['expected_knowledge_unit_ids']}` | `{top1}` | {rank_str} | {top1_sym} | "
            f"{m['reference_coverage']*100:.0f}% | {m['groundedness_score']*100:.0f}% | {m['procedural_order_score']*100:.0f}% | "
            f"{m['citation_score']*100:.0f}% | **{m['composite_score']*100:.1f}%** | `{r['end_to_end_classification']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for answer evaluation."""
    parser = argparse.ArgumentParser(
        description="Run Task 14 Gemini Answer-Quality Evaluation (Full 98 or Pilot)."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all 98 benchmark questions.",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run only the 10 pilot questions.",
    )
    parser.add_argument(
        "--question-ids",
        nargs="+",
        default=None,
        help="Custom list of question IDs to evaluate.",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "mock"],
        default="gemini",
        help="LLM provider (default: gemini).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Specific Gemini model name (default: from settings or gemini-3.6-flash).",
    )
    parser.add_argument(
        "--benchmark-file",
        type=Path,
        default=DEFAULT_BENCHMARK_FILE,
        help="Path to gold benchmark questions file.",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=DEFAULT_CACHE_FILE,
        help="Path to store/load answer cache.",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=None,
        help="Path to save JSON evaluation results.",
    )
    parser.add_argument(
        "--report-file",
        type=Path,
        default=None,
        help="Path to save Markdown report.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="Delay in seconds between Gemini API calls (default: 4.0s for free-tier safety).",
    )

    args = parser.parse_args(argv)

    # 1. Determine selected questions
    all_questions = load_gold_questions(args.benchmark_file)
    id_map = {q.question_id: q for q in all_questions}

    if args.question_ids:
        selected_ids = args.question_ids
    elif args.pilot:
        selected_ids = PILOT_QUESTION_IDS
    else:
        # Default: evaluate all questions in benchmark file
        selected_ids = [q.question_id for q in all_questions]

    selected_questions = [id_map[qid] for qid in selected_ids if qid in id_map]

    if not selected_questions:
        print(f"Error: None of the requested IDs {selected_ids} found in {args.benchmark_file}", file=sys.stderr)
        return 1

    # Determine default output file paths based on run scope
    is_full = len(selected_questions) == len(all_questions)
    results_file = args.results_file or (DEFAULT_FULL_RESULTS_FILE if is_full else PROJECT_ROOT / "data" / "evaluation" / "task14_pilot_results.json")
    report_file = args.report_file or (DEFAULT_FULL_REPORT_FILE if is_full else PROJECT_ROOT / "data" / "evaluation" / "task14_pilot_report.md")

    # 2. Build provider
    if args.provider == "mock":
        provider: LLMProvider = FakeLLMProvider(
            response="A point in technical drawing is an exact location represented as a small cross made of dashes."
        )
    else:
        if not settings.api_key:
            print("Error: EGAI_API_KEY / GEMINI_API_KEY must be set when using provider 'gemini'.", file=sys.stderr)
            return 1
        model = args.model or settings.llm_model or "gemini-3.6-flash"
        provider = GeminiProvider(api_key=settings.api_key, model=model, timeout=settings.llm_timeout)

    # 3. Pre-flight Safety Diagnostics & Validation
    cache = load_cache(args.cache_file)
    cached_count = sum(1 for q in selected_questions if q.question_id in cache and cache[q.question_id].get("answer"))
    uncached_count = len(selected_questions) - cached_count
    max_api_calls = uncached_count

    print("=" * 75)
    print("TASK 14 -- GEMINI ANSWER QUALITY EVALUATION PRE-FLIGHT CHECK")
    print("=" * 75)
    print(f"1. EXACT Gemini model name:            {getattr(provider, 'model', 'mock')}")
    print(f"2. Total benchmark questions to run:   {len(selected_questions)}")
    print(f"3. Number of cached answers available: {cached_count}")
    print(f"4. Number of UNCACHED questions:       {uncached_count}")
    print(f"5. Exact number of NEW API calls:      {max_api_calls}")
    print(f"6. Request delay between calls:        {args.delay} s")
    print(f"7. Timeout per request:                {settings.llm_timeout} s")
    print(f"8. Retry configuration:                3 attempts total (exponential backoff on 429/5xx)")
    print(f"9. Exact cache file path:              {args.cache_file}")
    print(f"10. Reusing Phase-2A cached answers:   YES ({cached_count} found in cache)")
    print("=" * 75)
    print()

    # Safety Assertion
    if is_full and uncached_count > 88:
        print(
            f"CRITICAL STOP: Uncached count ({uncached_count}) is greater than expected maximum (88). "
            "Cache may be missing or corrupt. Stopping to prevent unauthorized API calls.",
            file=sys.stderr,
        )
        return 1

    # 4. Run evaluation
    results, summary = run_evaluation_suite(
        provider=provider,
        questions=selected_questions,
        cache_file=args.cache_file,
        request_delay=args.delay,
    )

    # 5. Persist JSON results
    results_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary,
        "results": results,
    }
    results_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nJSON results saved to: {results_file}")

    # 6. Persist Markdown report
    title = "TASK 14 — FULL 98-QUESTION GEMINI ANSWER-QUALITY EVALUATION REPORT" if is_full else "TASK 14 — PILOT GEMINI ANSWER-QUALITY REPORT"
    report_md = generate_markdown_report(results, summary, title=title)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(report_md, encoding="utf-8")
    print(f"Markdown report saved to: {report_file}")

    # 7. Print summary
    print("\n" + "=" * 75)
    print("EVALUATION SUMMARY")
    print("=" * 75)
    print(f"Evaluated Questions:        {summary['evaluated_count']} / {summary['benchmark_question_count']}")
    print(f"API Calls Made:             {summary['api_calls_made']} (Served from cache: {summary['served_from_cache']})")
    print(f"Retrieval Recall@1:         {summary['mean_recall_at_1']*100:.2f}%")
    print(f"Retrieval Recall@3:         {summary['mean_recall_at_3']*100:.2f}%")
    print(f"Retrieval Recall@5:         {summary['mean_recall_at_5']*100:.2f}%")
    print(f"Retrieval MRR:              {summary['mean_mrr']:.4f}")
    print("-" * 75)
    print(f"Mean Reference Coverage:    {summary['mean_reference_coverage']*100:.2f}%")
    print(f"Mean Groundedness:          {summary['mean_groundedness_score']*100:.2f}%")
    print(f"Mean Procedural Order:      {summary['mean_procedural_order_score']*100:.2f}%")
    print(f"Mean Citation Score:        {summary['mean_citation_score']*100:.2f}%")
    print(f"Mean Composite Score:       {summary['mean_composite_score']*100:.2f}%")
    print("-" * 75)
    print(f"Top-1 Retrieval Success:    {summary['top1_retrieval_success_count']} / {summary['evaluated_count']} ({summary['mean_recall_at_1']*100:.1f}%)")
    print(f"Top-5 Retrieval Success:    {summary['top5_retrieval_success_count']} / {summary['evaluated_count']} ({summary['mean_recall_at_5']*100:.1f}%)")
    print(f"Top-1 Acceptable Answers:   {summary['top1_acceptable_answers']}")
    print(f"Top-5 Recoverable Answers:  {summary['top5_recoverable_acceptable_answers']}")
    print(f"Total Acceptable Answers:   {summary['total_acceptable_answers']} / {summary['evaluated_count']} ({summary['total_acceptable_answers']/summary['evaluated_count']*100:.1f}%)")
    print(f"True Generation Failures:   {summary['true_generation_failures']}")
    print(f"Unrecov. Retrieval Fails:   {summary['unrecoverable_retrieval_failures']}")
    print("=" * 75)

    return 0


if __name__ == "__main__":
    sys.exit(main())
