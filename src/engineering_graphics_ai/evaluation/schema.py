"""Schemas for reproducible human and automated evaluation."""

from datetime import datetime

from pydantic import BaseModel, Field


class RubricScores(BaseModel):
    correctness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    hallucination: int = Field(ge=1, le=5, description="5 means no unsupported claims.")
    procedural_quality: int = Field(ge=1, le=5)
    terminology: int = Field(ge=1, le=5)
    exam_quality: int = Field(ge=1, le=5)
    reviewer_notes: str | None = None


class ExperimentRecord(BaseModel):
    experiment_id: str
    timestamp: datetime
    model: str
    model_version: str | None = None
    prompt_version: str
    dataset_version: str
    retrieval_configuration: dict[str, object] | None = None
    retrieved_document_count: int = Field(default=0, ge=0)
