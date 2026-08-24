"""Schemas for reproducible human and automated evaluation."""

from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from engineering_graphics_ai.taxonomy import (
    Difficulty,
    QuestionType,
    get_module,
    get_topic,
)


class RubricScores(BaseModel):
    """Seven-dimension 1–5 rubric for evaluating a single generated answer.

    All scores use the same scale:
        1 — Very poor / completely wrong
        5 — Excellent / fully correct

    The ``hallucination`` score is inverted relative to intuition:
        5 means *no* unsupported claims (best possible).
        1 means the answer is primarily invented content (worst).
    """

    correctness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    hallucination: int = Field(ge=1, le=5, description="5 means no unsupported claims.")
    procedural_quality: int = Field(ge=1, le=5)
    terminology: int = Field(ge=1, le=5)
    exam_quality: int = Field(ge=1, le=5)
    reviewer_notes: str | None = None


class GoldEvaluationQuestion(BaseModel):
    """A manually curated, verified reference question for RAG evaluation.

    Each gold question maps to one or more specific KnowledgeUnit IDs in the
    corpus and provides a grounded reference answer against which model
    generations can be quantitatively evaluated.
    """

    question_id: str = Field(
        pattern=r"^GOLD-\d{3}$",
        description="Stable identifier for the gold evaluation question (e.g. GOLD-001).",
    )
    question: str = Field(
        min_length=1,
        description="The test question text.",
    )
    question_type: QuestionType = Field(
        description="Taxonomy classification for the question.",
    )
    difficulty: Difficulty = Field(
        description="Target difficulty level (easy, medium, hard).",
    )
    module_id: str = Field(
        pattern=r"^M[1-5]$",
        description="Course module ID (e.g. M1, M4).",
    )
    topic_id: str | None = Field(
        default=None,
        pattern=r"^M[1-5]-T\d{2}$",
        description="Topic ID within the module (e.g. M1-T01).",
    )
    expected_knowledge_unit_ids: list[str] = Field(
        min_length=1,
        description="Ordered list of KnowledgeUnit IDs (KU-XXXX) that ground this question.",
    )
    reference_answer: str = Field(
        min_length=1,
        description="Grounded reference answer derived strictly from the corresponding KnowledgeUnits.",
    )
    evaluation_notes: str | None = Field(
        default=None,
        description="Rubric notes or key criteria to check during answer evaluation.",
    )

    @field_validator("question_type", mode="before")
    @classmethod
    def normalize_question_type(cls, value: str | QuestionType) -> str | QuestionType:
        return value.replace("-", "_") if isinstance(value, str) else value

    @field_validator("module_id")
    @classmethod
    def module_id_exists(cls, value: str) -> str:
        if get_module(value) is None:
            raise ValueError(f"Unknown module ID: {value}")
        return value

    @field_validator("topic_id")
    @classmethod
    def topic_id_exists(cls, value: str | None) -> str | None:
        if value is not None and get_topic(value) is None:
            raise ValueError(f"Unknown topic ID: {value}")
        return value

    @field_validator("expected_knowledge_unit_ids")
    @classmethod
    def validate_knowledge_unit_ids(cls, values: list[str]) -> list[str]:
        if not values:
            raise ValueError("expected_knowledge_unit_ids must not be empty.")
        for ku_id in values:
            if not re.match(r"^KU-\d{4}$", ku_id):
                raise ValueError(f"Invalid KnowledgeUnit ID format: {ku_id}")
        return values


# Backward-compatible alias
GoldQuestion = GoldEvaluationQuestion


class ExperimentRecord(BaseModel):
    """A complete, reproducible record of one RAG experiment run.

    Designed to support Phase 6 quantitative comparison (base LLM, base + RAG,
    fine-tuned, fine-tuned + RAG). Every field needed to recreate or compare
    a run should be captured here.

    Preserved existing fields (unchanged for compatibility):
        experiment_id, timestamp, model, model_version, prompt_version,
        dataset_version, retrieval_configuration, retrieved_document_count.

    New fields added in Batch 1:
        question             — the input question sent to the RAG pipeline
        answer               — the LLM-generated answer (None if generation failed)
        rubric_scores        — human or automated rubric scores (None if not yet scored)
        retrieved_chunk_ids  — IDs of the KnowledgeUnits that were retrieved
        prompt_hash          — SHA-256 hex digest of the full prompt for reproducibility
    """

    # -- Identity & versioning ------------------------------------------------
    experiment_id: str = Field(
        description="Unique identifier for this experiment run (e.g. UUID or timestamp slug)."
    )
    timestamp: datetime = Field(
        description="UTC datetime when this experiment record was created."
    )

    # -- Model configuration --------------------------------------------------
    model: str = Field(description="LLM provider name (e.g. 'gemini', 'mock').")
    model_version: str | None = Field(
        default=None,
        description="Specific model version or tag (e.g. 'gemini-2.0-flash').",
    )

    # -- Prompt & dataset versioning ------------------------------------------
    prompt_version: str = Field(
        description="Version label of the prompt template (matches PROMPT_VERSION in rag/prompt.py)."
    )
    dataset_version: str = Field(
        description="Version string of the knowledge dataset used (matches Settings.dataset_version)."
    )

    # -- Retrieval configuration ----------------------------------------------
    retrieval_configuration: dict[str, object] | None = Field(
        default=None,
        description="Retrieval parameters (embedding model, limit, filters, etc.).",
    )
    retrieved_document_count: int = Field(
        default=0,
        ge=0,
        description="Number of knowledge units retrieved for this question.",
    )
    retrieved_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Ordered list of KnowledgeUnit IDs that were retrieved (highest score first).",
    )

    # -- Question & answer ----------------------------------------------------
    question: str = Field(
        min_length=1,
        description="The exact question sent to the RAG pipeline.",
    )
    answer: str | None = Field(
        default=None,
        description="The generated answer.  None if generation was not attempted or failed.",
    )

    # -- Evaluation -----------------------------------------------------------
    rubric_scores: RubricScores | None = Field(
        default=None,
        description="Human or automated rubric scores.  None until scored.",
    )
    prompt_hash: str | None = Field(
        default=None,
        description=(
            "SHA-256 hex digest of the full_prompt string sent to the LLM. "
            "Compute with: hashlib.sha256(prompt.full_prompt.encode()).hexdigest()"
        ),
    )
