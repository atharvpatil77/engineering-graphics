"""Evaluation runner for Engineering Graphics retrieval and RAG pipelines."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from pydantic import BaseModel, Field

from engineering_graphics_ai.config import settings
from engineering_graphics_ai.evaluation.metrics import (
    EvaluationSummary,
    RetrievalMetrics,
    aggregate_metrics,
    calculate_retrieval_metrics,
)
from engineering_graphics_ai.evaluation.schema import ExperimentRecord, GoldEvaluationQuestion
from engineering_graphics_ai.rag.prompt import PROMPT_VERSION, prompt_hash
from engineering_graphics_ai.retrieval.interfaces import Retriever


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GOLD_FILE = PROJECT_ROOT / "data" / "evaluation" / "gold_questions.jsonl"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "evaluations"


class QuestionEvaluationResult(BaseModel):
    """Evaluation result for an individual benchmark question."""

    question_id: str
    question: str
    expected_knowledge_unit_ids: list[str]
    retrieved_chunk_ids: list[str]
    retrieved_scores: list[float]
    metrics: RetrievalMetrics
    experiment_record: ExperimentRecord
    generated_answer: str | None = None


class EvaluationRunResult(BaseModel):
    """Complete results of an evaluation run including summary and records."""

    experiment_id: str
    timestamp: datetime
    summary: EvaluationSummary
    results: list[QuestionEvaluationResult]


def load_gold_questions(path: Path | str = DEFAULT_GOLD_FILE) -> list[GoldEvaluationQuestion]:
    """Load and validate gold evaluation questions from a JSONL file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Gold benchmark dataset not found: {file_path}")

    questions: list[GoldEvaluationQuestion] = []
    for line_number, line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {line_number} in {file_path}: {exc}") from exc
        questions.append(GoldEvaluationQuestion.model_validate(record))

    if not questions:
        raise ValueError(f"Gold benchmark dataset is empty: {file_path}")

    return questions


def run_evaluation(
    retriever: Retriever | None = None,
    gold_questions: Sequence[GoldEvaluationQuestion] | Path | str | None = None,
    limit: int = 5,
    generator=None,
    experiment_id: str | None = None,
    output_file: Path | str | None = None,
) -> EvaluationRunResult:
    """Run retrieval (and optional RAG generation) evaluation over gold questions.

    Args:
        retriever: An object implementing the ``Retriever`` protocol. If None,
                   a ``KnowledgeRetriever`` instance is loaded from the default index.
        gold_questions: A list of ``GoldEvaluationQuestion`` objects, or path to JSONL file.
        limit: Number of knowledge chunks to retrieve per question (default 5).
        generator: Optional ``RAGGenerator`` instance. If provided, full generation
                   is executed and recorded.
        experiment_id: Optional identifier; generated automatically if omitted.
        output_file: Optional path to save evaluation records as JSONL.

    Returns:
        An ``EvaluationRunResult`` with summary metrics and per-question records.
    """
    if retriever is None:
        from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever
        retriever = KnowledgeRetriever()

    if gold_questions is None:
        loaded_questions = load_gold_questions()
    elif isinstance(gold_questions, (str, Path)):
        loaded_questions = load_gold_questions(gold_questions)
    else:
        loaded_questions = list(gold_questions)

    run_id = experiment_id or f"eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"
    run_timestamp = datetime.now(timezone.utc)

    results: list[QuestionEvaluationResult] = []
    metrics_list: list[RetrievalMetrics] = []

    retrieval_config = {
        "limit": limit,
        "embedding_model": settings.embedding_model,
        "mode": "retrieval_only" if generator is None else "rag_generation",
    }

    for item in loaded_questions:
        chunks = retriever.search(item.question, limit=limit)
        retrieved_ids = [chunk.id for chunk in chunks]
        retrieved_scores = [float(chunk.score) for chunk in chunks]

        metrics = calculate_retrieval_metrics(
            retrieved_ids=retrieved_ids,
            expected_ids=item.expected_knowledge_unit_ids,
        )
        metrics_list.append(metrics)

        generated_answer: str | None = None
        computed_prompt_hash: str | None = None
        model_name = "retrieval_only"
        model_version = None

        if generator is not None:
            model_name = getattr(generator.provider, "__class__", type("")).__name__
            model_version = getattr(generator.provider, "model", None)
            generation = generator.generate(item.question, limit=limit)
            generated_answer = generation.answer
            computed_prompt_hash = prompt_hash(generation.prompt)

        record = ExperimentRecord(
            experiment_id=f"{run_id}:{item.question_id}",
            timestamp=run_timestamp,
            model=model_name,
            model_version=model_version,
            prompt_version=PROMPT_VERSION,
            dataset_version=settings.dataset_version,
            retrieval_configuration=retrieval_config,
            retrieved_document_count=len(chunks),
            retrieved_chunk_ids=retrieved_ids,
            question=item.question,
            answer=generated_answer,
            rubric_scores=None,
            prompt_hash=computed_prompt_hash,
        )

        results.append(
            QuestionEvaluationResult(
                question_id=item.question_id,
                question=item.question,
                expected_knowledge_unit_ids=item.expected_knowledge_unit_ids,
                retrieved_chunk_ids=retrieved_ids,
                retrieved_scores=retrieved_scores,
                metrics=metrics,
                experiment_record=record,
                generated_answer=generated_answer,
            )
        )

    summary = aggregate_metrics(metrics_list)
    run_result = EvaluationRunResult(
        experiment_id=run_id,
        timestamp=run_timestamp,
        summary=summary,
        results=results,
    )

    if output_file is not None:
        target_path = Path(output_file)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(res.experiment_record.model_dump(mode="json"), sort_keys=True)
            for res in results
        ]
        target_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return run_result


def format_evaluation_report(run_result: EvaluationRunResult, verbose: bool = False) -> str:
    """Produce a human-readable text summary of evaluation results."""
    summary = run_result.summary
    lines = [
        "=" * 60,
        f"ENGINEERING GRAPHICS AI — RETRIEVAL EVALUATION REPORT",
        f"Experiment ID: {run_result.experiment_id}",
        f"Timestamp:     {run_result.timestamp.isoformat()}",
        "=" * 60,
        f"Questions Evaluated: {summary.question_count}",
        "-" * 60,
        f"Recall@1: {summary.mean_recall_at_1:.4f}  ({summary.mean_recall_at_1 * 100:.1f}%)",
        f"Recall@3: {summary.mean_recall_at_3:.4f}  ({summary.mean_recall_at_3 * 100:.1f}%)",
        f"Recall@5: {summary.mean_recall_at_5:.4f}  ({summary.mean_recall_at_5 * 100:.1f}%)",
        f"MRR:      {summary.mean_reciprocal_rank:.4f}",
        "=" * 60,
    ]

    missed_top1 = [r for r in run_result.results if r.metrics.recall_at_1 == 0.0]
    missed_top5 = [r for r in run_result.results if r.metrics.recall_at_5 == 0.0]

    lines.append(f"\nMissed in Top 1 ({len(missed_top1)} / {summary.question_count}):")
    for r in missed_top1:
        rank_str = f"Rank {r.metrics.first_relevant_rank}" if r.metrics.first_relevant_rank else "Not in top-5"
        lines.append(
            f"  [{r.question_id}] Expected: {r.expected_knowledge_unit_ids} | "
            f"Found: {rank_str} | Retrieved Top-1: {r.retrieved_chunk_ids[:1]}"
        )

    if missed_top5:
        lines.append(f"\nMissed completely in Top 5 ({len(missed_top5)} / {summary.question_count}):")
        for r in missed_top5:
            lines.append(
                f"  [{r.question_id}] {r.question[:65]}...\n"
                f"       Expected: {r.expected_knowledge_unit_ids} | Retrieved: {r.retrieved_chunk_ids}"
            )
    else:
        lines.append("\nAll questions had at least one expected KU in Top 5! (100% Recall@5)")

    if verbose:
        lines.append("\n" + "=" * 60)
        lines.append("PER-QUESTION DETAIL")
        lines.append("-" * 60)
        for r in run_result.results:
            status = "HIT@1" if r.metrics.recall_at_1 == 1.0 else ("HIT@5" if r.metrics.recall_at_5 == 1.0 else "MISS")
            lines.append(
                f"{r.question_id:8} [{status:5}] RR={r.metrics.reciprocal_rank:.2f} | "
                f"Expected: {r.expected_knowledge_unit_ids} | Retrieved: {r.retrieved_chunk_ids}"
            )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running evaluation."""
    parser = argparse.ArgumentParser(
        description="Run Engineering Graphics AI retrieval evaluation over the gold benchmark."
    )
    parser.add_argument(
        "--gold-file",
        type=Path,
        default=DEFAULT_GOLD_FILE,
        help="Path to the gold questions JSONL file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of chunks to retrieve per question (default: 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional destination JSONL file to persist ExperimentRecord lines.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed per-question retrieval diagnostics.",
    )

    args = parser.parse_args(argv)

    try:
        run_result = run_evaluation(
            gold_questions=args.gold_file,
            limit=args.limit,
            output_file=args.output,
        )
        report = format_evaluation_report(run_result, verbose=args.verbose)
        print(report)
        return 0
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
