"""Structured data contracts for questions and source provenance."""

from pydantic import BaseModel, Field, field_validator

from engineering_graphics_ai.taxonomy import (
    CrossModuleCapability,
    Difficulty,
    KnowledgeClassification,
    QuestionType,
    get_subtopic,
    get_topic,
    valid_topics,
)


class SourceMetadata(BaseModel):
    source: str
    document: str | None = None
    chapter: str | None = None
    page: str | None = None
    topic: str | None = None
    knowledge_classification: KnowledgeClassification | None = None


class EngineeringGraphicsQuestion(BaseModel):
    id: str = Field(pattern=r"^EG-\d{3}$")
    topic: str
    subtopic: str
    question_type: QuestionType
    difficulty: Difficulty
    question: str = Field(min_length=1)
    context: str | None = None
    expected_capabilities: list[str] = Field(min_length=1)
    ideal_answer: str = Field(min_length=1)
    key_concepts: list[str] = Field(default_factory=list)
    common_mistakes: list[str] = Field(default_factory=list)
    source: SourceMetadata | None = None
    module_id: str | None = Field(default=None, pattern=r"^M[1-5]$")
    topic_id: str | None = Field(default=None, pattern=r"^M[1-5]-T\d{2}$")
    subtopic_id: str | None = Field(default=None, pattern=r"^M[1-5]-T\d{2}-S\d{2}$")
    capabilities: list[CrossModuleCapability] = Field(default_factory=list)

    @field_validator("question_type", mode="before")
    @classmethod
    def normalize_legacy_question_type(cls, value: str | QuestionType) -> str | QuestionType:
        """Accept Phase 1 hyphenated labels while storing standardized labels."""
        return value.replace("-", "_") if isinstance(value, str) else value

    @field_validator("topic")
    @classmethod
    def topic_is_known(cls, value: str) -> str:
        if value not in valid_topics():
            raise ValueError(f"Unknown topic: {value}")
        return value

    @field_validator("topic_id")
    @classmethod
    def topic_id_is_known(cls, value: str | None) -> str | None:
        if value is not None and get_topic(value) is None:
            raise ValueError(f"Unknown topic ID: {value}")
        return value

    @field_validator("subtopic_id")
    @classmethod
    def subtopic_id_is_known(cls, value: str | None) -> str | None:
        if value is not None and get_subtopic(value) is None:
            raise ValueError(f"Unknown subtopic ID: {value}")
        return value
