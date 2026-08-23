"""Structured data contract for Engineering Graphics knowledge units."""

from enum import Enum

from pydantic import BaseModel, Field, field_validator

from engineering_graphics_ai.taxonomy import (
    get_subtopic,
    get_topic,
)


class KnowledgeType(str, Enum):
    """Types of engineering knowledge represented by a knowledge unit."""

    DEFINITION = "definition"
    CONCEPT = "concept"
    PRINCIPLE = "principle"
    PROCEDURE = "procedure"
    EXAMPLE = "example"
    PROBLEM = "problem"
    VISUAL_EXPLANATION = "visual_explanation"


class KnowledgeUnit(BaseModel):
    """A grounded unit of Engineering Graphics knowledge."""

    id: str = Field(pattern=r"^KU-\d{4}$")

    knowledge_type: KnowledgeType

    title: str = Field(min_length=1)
    content: str = Field(min_length=1)

    module_id: str | None = Field(
        default=None,
        pattern=r"^M[1-5]$",
    )

    topic_id: str | None = Field(
        default=None,
        pattern=r"^M[1-5]-T\d{2}$",
    )

    subtopic_id: str | None = Field(
        default=None,
        pattern=r"^M[1-5]-T\d{2}-S\d{2}$",
    )

    key_concepts: list[str] = Field(default_factory=list)

    procedure_steps: list[str] = Field(default_factory=list)

    common_mistakes: list[str] = Field(default_factory=list)

    visual_reference: str | None = None

    source_id: str
    document_id: str
    content_unit_id: str
    page_number: int = Field(ge=1)

    source_url: str | None = None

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

    @field_validator("subtopic_id")
    @classmethod
    def subtopic_matches_topic(cls, value: str | None, info):
        if value is None:
            return value

        topic_id = info.data.get("topic_id")

        if topic_id is not None and not value.startswith(f"{topic_id}-"):
            raise ValueError(
                f"Subtopic ID {value} does not belong to topic {topic_id}"
            )

        return value