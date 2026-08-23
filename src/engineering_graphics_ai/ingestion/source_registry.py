"""Typed source registry for prospective Engineering Graphics references."""

import json
import hashlib
import re
from datetime import date
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator

from engineering_graphics_ai.taxonomy import get_module, get_subtopic, get_topic


class SourceType(str, Enum):
    CURRICULUM = "curriculum"
    CURRICULUM_PRACTICAL = "curriculum_practical"
    OPEN_COURSEWARE_CANDIDATE = "open_courseware_candidate"
    INSTITUTIONAL_RESOURCE = "institutional_resource"
    ARCHIVED_COURSEWARE = "archived_courseware"
    OPEN_EDUCATIONAL_RESOURCE = "open_educational_resource"
    OFFICIAL_STANDARD = "official_standard"
    UNIVERSITY_COURSEWARE = "university_courseware"
    USER_PROVIDED = "user_provided"
    FACULTY_PROVIDED = "faculty_provided"
    QUESTION_BANK = "question_bank"
    PREVIOUS_YEAR_QUESTION = "previous_year_question"
    TEXTBOOK_REFERENCE = "textbook_reference"
    ORIGINAL_PROJECT_MATERIAL = "original_project_material"
    VISUAL_DATASET = "visual_dataset"
    CAD_DATASET = "cad_dataset"
    AR_DATASET = "ar_dataset"


class UsageStatus(str, Enum):
    USER_PROVIDED = "user_provided"
    PUBLIC_REFERENCE = "public_reference"
    LICENSE_VERIFIED = "license_verified"
    LICENSE_UNKNOWN = "license_unknown"
    PERMISSION_REQUIRED = "permission_required"
    RESTRICTED = "restricted"


class WorkflowStatus(str, Enum):
    DISCOVERED = "discovered"
    REVIEWED = "reviewed"
    APPROVED = "approved"
    COLLECTED = "collected"
    INGESTED = "ingested"
    PROCESSED = "processed"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FileType(str, Enum):
    PDF = ".pdf"
    HTML = ".html"
    TXT = ".txt"
    DOCX = ".docx"
    PPTX = ".pptx"
    JSON = ".json"


class CollectionMetadata(BaseModel):
    """Provenance for an original local source file; never extracted content."""

    local_path: str
    original_url: HttpUrl | None = None
    original_filename: str
    collection_date: date
    file_type: FileType
    checksum_sha256: str | None = None
    collection_notes: str | None = None

    @field_validator("local_path")
    @classmethod
    def local_path_is_project_relative(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Collection paths must be relative to the project root.")
        return value.replace("\\", "/")

    @field_validator("checksum_sha256")
    @classmethod
    def checksum_is_sha256(cls, value: str | None) -> str | None:
        if value is not None and (len(value) != 64 or any(char not in "0123456789abcdef" for char in value.lower())):
            raise ValueError("checksum_sha256 must be a 64-character hexadecimal SHA-256 digest.")
        return value


class CurriculumAlignment(BaseModel):
    module_ids: list[str] = Field(default_factory=list)
    topic_ids: list[str] = Field(default_factory=list)
    subtopic_ids: list[str] = Field(default_factory=list)

    @field_validator("module_ids")
    @classmethod
    def module_ids_exist(cls, values: list[str]) -> list[str]:
        if any(get_module(value) is None for value in values):
            raise ValueError("Curriculum alignment contains an unknown module ID.")
        return values

    @field_validator("topic_ids")
    @classmethod
    def topic_ids_exist(cls, values: list[str]) -> list[str]:
        if any(get_topic(value) is None for value in values):
            raise ValueError("Curriculum alignment contains an unknown topic ID.")
        return values

    @field_validator("subtopic_ids")
    @classmethod
    def subtopic_ids_exist(cls, values: list[str]) -> list[str]:
        if any(get_subtopic(value) is None for value in values):
            raise ValueError("Curriculum alignment contains an unknown subtopic ID.")
        return values


class SourceRecord(BaseModel):
    source_id: str
    title: str
    provider: str
    institution: str | None = None
    source_type: SourceType
    url: HttpUrl | None = None
    status: UsageStatus
    license_or_usage_status: UsageStatus
    workflow_status: WorkflowStatus
    description: str
    priority: Priority
    curriculum_alignment: CurriculumAlignment = Field(default_factory=CurriculumAlignment)
    allowed_for_ingestion: bool = False
    allowed_for_training: bool = False
    allowed_for_evaluation: bool = False
    allowed_for_derivative_content: bool = False
    collected: bool = False
    local_reference: str | None = None
    collection: CollectionMetadata | None = None
    collections: list[CollectionMetadata] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("source_id")
    @classmethod
    def source_id_is_stable(cls, value: str) -> str:
        if re.fullmatch(r"S\d+(?:-[A-Z])?", value) is None:
            raise ValueError("Source IDs must use S followed by digits, with an optional uppercase letter suffix.")
        return value

    @model_validator(mode="after")
    def collection_has_local_reference(self) -> "SourceRecord":
        has_collection_metadata = self.collection is not None or bool(self.collections)
        if self.collected and not has_collection_metadata:
            raise ValueError("A collected source must have collection metadata.")
        if not self.collected and (self.local_reference is not None or has_collection_metadata):
            raise ValueError("An uncollected source cannot have a local file reference.")
        if self.collection is not None and self.collections:
            raise ValueError("Use either collection or collections, not both.")
        if self.collection is not None and self.local_reference != self.collection.local_path:
            raise ValueError("local_reference must match collection.local_path.")
        if self.collections and self.local_reference is not None:
            raise ValueError("A source with multiple collections cannot use local_reference.")
        if self.collected and self.workflow_status is not WorkflowStatus.COLLECTED:
            raise ValueError("A collected source must have workflow_status 'collected'.")
        return self


class SourceRegistry(BaseModel):
    sources: list[SourceRecord]

    @model_validator(mode="after")
    def source_ids_are_unique(self) -> "SourceRegistry":
        source_ids = [source.source_id for source in self.sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Source IDs must be unique.")
        return self


def load_source_registry(path: Path) -> SourceRegistry:
    """Load and validate a registry manifest without collecting source content."""
    return SourceRegistry.model_validate_json(path.read_text(encoding="utf-8"))


def dump_source_registry(registry: SourceRegistry) -> str:
    """Return stable, machine-readable JSON for inspection or controlled updates."""
    return json.dumps(registry.model_dump(mode="json"), indent=2) + "\n"


def validate_collected_files(registry: SourceRegistry, project_root: Path) -> None:
    """Verify local-file provenance without reading or ingesting source content."""
    root = project_root.resolve()
    for source in registry.sources:
        if not source.collected:
            continue
        records = [source.collection] if source.collection is not None else source.collections
        for record in records:
            file_path = (root / record.local_path).resolve()
            if not file_path.is_relative_to(root) or not file_path.is_file():
                raise FileNotFoundError(f"Collected source {source.source_id} is missing: {file_path}")
            if file_path.suffix.lower() != record.file_type.value:
                raise ValueError(f"Collected source {source.source_id} file type does not match its local file.")
            if record.checksum_sha256:
                digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
                if digest != record.checksum_sha256:
                    raise ValueError(f"Collected source {source.source_id} checksum does not match.")
