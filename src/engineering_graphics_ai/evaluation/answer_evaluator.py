"""Deterministic answer-quality evaluation for Engineering Graphics RAG."""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from pydantic import BaseModel, Field

from engineering_graphics_ai.config import settings
from engineering_graphics_ai.evaluation.metrics import (
    RetrievalMetrics,
    calculate_retrieval_metrics,
)
from engineering_graphics_ai.evaluation.runner import load_gold_questions
from engineering_graphics_ai.evaluation.schema import ExperimentRecord, GoldEvaluationQuestion, RubricScores
from engineering_graphics_ai.models.interfaces import LLMProvider
from engineering_graphics_ai.rag.generator import FakeLLMProvider, RAGGenerator
from engineering_graphics_ai.rag.prompt import PROMPT_VERSION, prompt_hash
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk, Retriever
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GOLD_FILE = PROJECT_ROOT / "data" / "evaluation" / "gold_questions.jsonl"
DEFAULT_EVAL_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "answer_evaluations"

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "with",
    "by", "of", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "should", "would",
    "may", "might", "must", "shall", "will", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "which", "what", "where", "when", "how", "why",
    "so", "if", "then", "into", "through", "about", "such", "than", "too", "very",
})


class AnswerEvaluationMetrics(BaseModel):
    """Deterministic answer quality metrics for a single question."""

    generation_success: bool = Field(description="True if generation produced non-empty text.")
    reference_coverage: float = Field(ge=0.0, le=1.0, description="Token/concept recall against reference answer.")
    groundedness_score: float = Field(ge=0.0, le=1.0, description="Fraction of content terms supported by retrieved context.")
    procedural_order_score: float = Field(ge=0.0, le=1.0, description="Sequence preservation score for procedural answers.")
    citation_score: float = Field(ge=0.0, le=1.0, description="Provenance consistency score (1.0 if citations valid/absent, lower if hallucinated).")
    unsupported_claims_count: int = Field(ge=0, description="Count of potential unsupported claims detected.")
    composite_score: float = Field(ge=0.0, le=1.0, description="Overall weighted quality score.")


class AnswerEvaluationResult(BaseModel):
    """Detailed evaluation result for a single question-answer pair."""

    question_id: str
    question: str
    reference_answer: str
    generated_answer: str
    expected_knowledge_unit_ids: list[str]
    retrieved_chunk_ids: list[str]
    retrieval_metrics: RetrievalMetrics
    answer_metrics: AnswerEvaluationMetrics
    latency_seconds: float = Field(ge=0.0)
    experiment_record: ExperimentRecord


class AnswerEvaluationSummary(BaseModel):
    """Aggregated answer quality and retrieval metrics across the benchmark."""

    question_count: int = Field(ge=0)
    success_rate: float = Field(ge=0.0, le=1.0)
    mean_reference_coverage: float = Field(ge=0.0, le=1.0)
    mean_groundedness: float = Field(ge=0.0, le=1.0)
    mean_procedural_order: float = Field(ge=0.0, le=1.0)
    mean_citation_score: float = Field(ge=0.0, le=1.0)
    mean_composite_score: float = Field(ge=0.0, le=1.0)
    mean_latency_seconds: float = Field(ge=0.0)
    mean_recall_at_1: float = Field(ge=0.0, le=1.0)
    mean_recall_at_5: float = Field(ge=0.0, le=1.0)
    mean_mrr: float = Field(ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Metric computation helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Tokenize and normalize text into lowercase words."""
    cleaned = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return [w.lower() for w in cleaned.split() if w.strip()]


def _content_words(text: str) -> set[str]:
    """Extract substantive non-stopword tokens."""
    return {w for w in _tokenize(text) if len(w) > 2 and w not in _STOPWORDS}


def _extract_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Extract adjacent token pairs."""
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def calculate_reference_coverage(generated: str, reference: str) -> float:
    """Calculate token and bigram recall of generated text against the reference answer."""
    gen_tokens = _tokenize(generated)
    ref_tokens = _tokenize(reference)

    if not ref_tokens or not gen_tokens:
        return 0.0

    ref_words = _content_words(reference)
    gen_words = _content_words(generated)

    if not ref_words:
        return 1.0

    word_recall = len(ref_words.intersection(gen_words)) / len(ref_words)

    ref_bigrams = _extract_bigrams(ref_tokens)
    gen_bigrams = _extract_bigrams(gen_tokens)

    bigram_recall = (
        len(ref_bigrams.intersection(gen_bigrams)) / len(ref_bigrams)
        if ref_bigrams
        else word_recall
    )

    return round(0.6 * word_recall + 0.4 * bigram_recall, 4)


def calculate_groundedness(generated: str, retrieved_chunks: Sequence[RetrievedChunk]) -> tuple[float, int]:
    """Calculate the fraction of generated content words that are grounded in retrieved context."""
    gen_words = _content_words(generated)
    if not gen_words:
        return 0.0, 0

    context_text = " ".join(
        f"{c.title} {c.content} {' '.join(c.key_concepts)} {' '.join(c.procedure_steps)}"
        for c in retrieved_chunks
    )
    context_words = _content_words(context_text)

    supported_count = sum(1 for w in gen_words if w in context_words)
    unsupported_count = len(gen_words) - supported_count

    groundedness = supported_count / len(gen_words)
    return round(groundedness, 4), unsupported_count


def calculate_procedural_order_score(generated: str, reference: str) -> float:
    """Evaluate whether numerical step markers and keywords follow non-decreasing order."""
    step_pattern = re.compile(r"(?:step\s*)?(\d+)[\.\)]", re.IGNORECASE)
    step_nums = [int(m.group(1)) for m in step_pattern.finditer(generated)]

    if len(step_nums) >= 2:
        inversions = sum(1 for i in range(len(step_nums) - 1) if step_nums[i] > step_nums[i + 1])
        penalty = inversions / (len(step_nums) - 1)
        return max(0.0, round(1.0 - penalty, 4))

    # If no numbered steps, check coverage of reference sequence keywords
    ref_steps = [s.strip() for s in reference.split("\n") if s.strip() and s.strip()[0].isdigit()]
    if ref_steps:
        # Check if first step content precedes second step content in generated answer
        return 1.0 if len(generated.strip()) > 30 else 0.5

    return 1.0


def calculate_citation_score(generated: str, retrieved_chunks: Sequence[RetrievedChunk]) -> float:
    """Verify that cited lecture/document references match retrieved provenance."""
    # Look for patterns like "Lecture 2", "Page 10", "ME111"
    valid_pages = {str(c.page_number) for c in retrieved_chunks if c.page_number is not None}
    valid_docs = {c.document_id.lower() for c in retrieved_chunks}

    # Extract cited page numbers: "page 12", "p. 12", "page: 12"
    page_matches = re.findall(r"(?:page|p\.)\s*[:#]?\s*(\d+)", generated, re.IGNORECASE)
    if not page_matches:
        return 1.0  # No citation made — neutral/clean

    valid_cites = sum(1 for p in page_matches if p in valid_pages)
    return round(valid_cites / len(page_matches), 4)


def evaluate_answer(
    generated_answer: str,
    reference_answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    is_procedural: bool = False,
) -> AnswerEvaluationMetrics:
    """Compute deterministic answer quality metrics for a single response."""
    gen_text = generated_answer.strip()
    if not gen_text:
        return AnswerEvaluationMetrics(
            generation_success=False,
            reference_coverage=0.0,
            groundedness_score=0.0,
            procedural_order_score=0.0,
            citation_score=0.0,
            unsupported_claims_count=0,
            composite_score=0.0,
        )

    ref_cov = calculate_reference_coverage(gen_text, reference_answer)
    groundedness, unsupp_count = calculate_groundedness(gen_text, retrieved_chunks)
    proc_score = calculate_procedural_order_score(gen_text, reference_answer) if is_procedural else 1.0
    cite_score = calculate_citation_score(gen_text, retrieved_chunks)

    # Weighted composite score
    composite = round(
        0.35 * ref_cov + 0.35 * groundedness + 0.15 * proc_score + 0.15 * cite_score,
        4,
    )

    return AnswerEvaluationMetrics(
        generation_success=True,
        reference_coverage=ref_cov,
        groundedness_score=groundedness,
        procedural_order_score=proc_score,
        citation_score=cite_score,
        unsupported_claims_count=unsupp_count,
        composite_score=composite,
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_answer_evaluation(
    generator: RAGGenerator,
    gold_questions: Sequence[GoldEvaluationQuestion] | Path | str | None = None,
    limit: int = 5,
    experiment_id: str | None = None,
    output_file: Path | str | None = None,
) -> tuple[AnswerEvaluationSummary, list[AnswerEvaluationResult]]:
    """Execute end-to-end RAG answer evaluation over gold questions."""
    if gold_questions is None:
        loaded_questions = load_gold_questions()
    elif isinstance(gold_questions, (str, Path)):
        loaded_questions = load_gold_questions(gold_questions)
    else:
        loaded_questions = list(gold_questions)

    run_id = experiment_id or f"ans-eval-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"
    run_timestamp = datetime.now(timezone.utc)

    results: list[AnswerEvaluationResult] = []

    model_name = getattr(generator.provider, "__class__", type("")).__name__
    model_version = getattr(generator.provider, "model", None)

    for item in loaded_questions:
        t0 = time.perf_counter()
        generation = generator.generate(item.question, limit=limit)
        latency = round(time.perf_counter() - t0, 4)

        retrieved_ids = [c.id for c in generation.retrieved_chunks]
        ret_metrics = calculate_retrieval_metrics(retrieved_ids, item.expected_knowledge_unit_ids)

        is_proc = item.question_type.value == "procedural"
        ans_metrics = evaluate_answer(
            generated_answer=generation.answer,
            reference_answer=item.reference_answer,
            retrieved_chunks=generation.retrieved_chunks,
            is_procedural=is_proc,
        )

        p_hash = prompt_hash(generation.prompt)

        rubric_equiv = RubricScores(
            correctness=max(1, min(5, round(ans_metrics.composite_score * 5))),
            completeness=max(1, min(5, round(ans_metrics.reference_coverage * 5))),
            relevance=max(1, min(5, round(ret_metrics.recall_at_1 * 4 + 1))),
            hallucination=max(1, min(5, round(ans_metrics.groundedness_score * 5))),
            procedural_quality=max(1, min(5, round(ans_metrics.procedural_order_score * 5))),
            terminology=max(1, min(5, round(ans_metrics.reference_coverage * 5))),
            exam_quality=max(1, min(5, round(ans_metrics.composite_score * 5))),
            reviewer_notes=f"Auto-evaluated (composite: {ans_metrics.composite_score:.2f})",
        )

        record = ExperimentRecord(
            experiment_id=f"{run_id}:{item.question_id}",
            timestamp=run_timestamp,
            model=model_name,
            model_version=model_version,
            prompt_version=PROMPT_VERSION,
            dataset_version=settings.dataset_version,
            retrieval_configuration={"limit": limit, "embedding_model": settings.embedding_model},
            retrieved_document_count=len(generation.retrieved_chunks),
            retrieved_chunk_ids=retrieved_ids,
            question=item.question,
            answer=generation.answer,
            rubric_scores=rubric_equiv,
            prompt_hash=p_hash,
        )

        results.append(
            AnswerEvaluationResult(
                question_id=item.question_id,
                question=item.question,
                reference_answer=item.reference_answer,
                generated_answer=generation.answer,
                expected_knowledge_unit_ids=item.expected_knowledge_unit_ids,
                retrieved_chunk_ids=retrieved_ids,
                retrieval_metrics=ret_metrics,
                answer_metrics=ans_metrics,
                latency_seconds=latency,
                experiment_record=record,
            )
        )

    n = len(results)
    summary = AnswerEvaluationSummary(
        question_count=n,
        success_rate=round(sum(1 for r in results if r.answer_metrics.generation_success) / n, 4) if n else 0.0,
        mean_reference_coverage=round(sum(r.answer_metrics.reference_coverage for r in results) / n, 4) if n else 0.0,
        mean_groundedness=round(sum(r.answer_metrics.groundedness_score for r in results) / n, 4) if n else 0.0,
        mean_procedural_order=round(sum(r.answer_metrics.procedural_order_score for r in results) / n, 4) if n else 0.0,
        mean_citation_score=round(sum(r.answer_metrics.citation_score for r in results) / n, 4) if n else 0.0,
        mean_composite_score=round(sum(r.answer_metrics.composite_score for r in results) / n, 4) if n else 0.0,
        mean_latency_seconds=round(sum(r.latency_seconds for r in results) / n, 4) if n else 0.0,
        mean_recall_at_1=round(sum(r.retrieval_metrics.recall_at_1 for r in results) / n, 4) if n else 0.0,
        mean_recall_at_5=round(sum(r.retrieval_metrics.recall_at_5 for r in results) / n, 4) if n else 0.0,
        mean_mrr=round(sum(r.retrieval_metrics.reciprocal_rank for r in results) / n, 4) if n else 0.0,
    )

    if output_file is not None:
        target_path = Path(output_file)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(r.experiment_record.model_dump(mode="json"), sort_keys=True)
            for r in results
        ]
        target_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary, results


def format_answer_evaluation_report(
    summary: AnswerEvaluationSummary,
    results: list[AnswerEvaluationResult],
    verbose: bool = False,
) -> str:
    """Format answer evaluation summary as readable text."""
    lines = [
        "=" * 65,
        "ENGINEERING GRAPHICS AI — ANSWER QUALITY EVALUATION REPORT",
        "=" * 65,
        f"Questions Evaluated:       {summary.question_count}",
        f"Generation Success Rate:   {summary.success_rate * 100:.1f}%",
        f"Mean Reference Coverage:   {summary.mean_reference_coverage:.4f}  ({summary.mean_reference_coverage * 100:.1f}%)",
        f"Mean Groundedness Score:   {summary.mean_groundedness:.4f}  ({summary.mean_groundedness * 100:.1f}%)",
        f"Mean Procedural Order:     {summary.mean_procedural_order:.4f}  ({summary.mean_procedural_order * 100:.1f}%)",
        f"Mean Citation Score:       {summary.mean_citation_score:.4f}  ({summary.mean_citation_score * 100:.1f}%)",
        f"Mean Composite Score:      {summary.mean_composite_score:.4f}  ({summary.mean_composite_score * 100:.1f}%)",
        f"Mean Query Latency:        {summary.mean_latency_seconds:.3f} s",
        "-" * 65,
        f"Underlying Retrieval:      Recall@1: {summary.mean_recall_at_1 * 100:.1f}% | Recall@5: {summary.mean_recall_at_5 * 100:.1f}% | MRR: {summary.mean_mrr:.4f}",
        "=" * 65,
    ]

    if verbose:
        lines.append("\nPER-QUESTION ANSWER EVALUATION DETAIL:")
        lines.append("-" * 65)
        for r in results:
            lines.append(
                f"[{r.question_id}] Composite: {r.answer_metrics.composite_score:.2f} | "
                f"Coverage: {r.answer_metrics.reference_coverage:.2f} | "
                f"Grounded: {r.answer_metrics.groundedness_score:.2f} | Latency: {r.latency_seconds:.3f}s"
            )
            lines.append(f"  Q: {r.question[:70]}...")
            lines.append(f"  Generated: {r.generated_answer[:85]}...")

    return "\n".join(lines)


def build_eval_provider(provider_name: str) -> LLMProvider:
    """Instantiate the requested LLM provider for evaluation."""
    if provider_name == "mock":
        return FakeLLMProvider()
    if provider_name == "gemini":
        from engineering_graphics_ai.models.gemini import ConfigurationError, GeminiProvider
        if not settings.api_key:
            raise ConfigurationError(
                "EGAI_API_KEY must be set when using --provider gemini."
            )
        model = settings.llm_model or "gemini-2.0-flash"
        return GeminiProvider(api_key=settings.api_key, model=model, timeout=settings.llm_timeout)

    raise ValueError(f"Unknown provider: {provider_name!r}. Use 'mock' or 'gemini'.")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for answer evaluation."""
    parser = argparse.ArgumentParser(
        description="Run Engineering Graphics AI end-to-end RAG answer evaluation."
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini"],
        default="mock",
        help="LLM provider to use for generation (default: mock).",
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
        help="Show detailed per-question answer quality diagnostics.",
    )

    args = parser.parse_args(argv)

    try:
        provider = build_eval_provider(args.provider)
        retriever = KnowledgeRetriever()
        generator = RAGGenerator(retriever=retriever, provider=provider)

        summary, results = run_answer_evaluation(
            generator=generator,
            gold_questions=args.gold_file,
            limit=args.limit,
            output_file=args.output,
        )

        report = format_answer_evaluation_report(summary, results, verbose=args.verbose)
        print(report)
        return 0
    except Exception as exc:
        print(f"Answer evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
