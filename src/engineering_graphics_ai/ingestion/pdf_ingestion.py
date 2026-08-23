"""Deterministic, page-level PDF ingestion for approved collected sources.

This module extracts text and inventories page visual objects only. It does not
perform OCR, diagram interpretation, chunking, embedding, retrieval, or model
inference.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from enum import Enum
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field, field_validator, model_validator

from engineering_graphics_ai.ingestion.source_registry import SourceRecord, load_source_registry
from engineering_graphics_ai.taxonomy import get_module, get_subtopic, get_topic


class ContentType(str, Enum):
    TEXT = "text"
    HEADING = "heading"
    VISUAL_REFERENCE = "visual_reference"
    MIXED = "mixed"


class ExtractionMethod(str, Enum):
    PYMUPDF_TEXT_AND_OBJECT_INVENTORY = "pymupdf_text_and_object_inventory"


class TextQuality(str, Enum):
    GOOD = "good"
    SPARSE = "sparse"
    FRAGMENTED = "fragmented"
    EMPTY = "empty"


class VisualType(str, Enum):
    ENGINEERING_DIAGRAM_CANDIDATE = "engineering_diagram_candidate"
    DECORATIVE_VISUAL = "decorative_visual"
    MIXED_TEXT_VISUAL = "mixed_text_visual"
    UNKNOWN = "unknown"


class OcrStatus(str, Enum):
    NOT_REQUESTED = "not_requested"
    UNAVAILABLE = "unavailable"
    NOT_USED = "not_used"


class TextDiagnostics(BaseModel):
    character_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    average_fragment_length: float = Field(ge=0)
    one_character_fragment_ratio: float = Field(ge=0, le=1)
    whitespace_ratio: float = Field(ge=0, le=1)
    vertical_word_ratio: float = Field(ge=0, le=1)
    meaningful_text_present: bool
    text_quality: TextQuality


class IngestedPage(BaseModel):
    """A page-level content unit with provenance retained from its raw PDF."""

    content_unit_id: str
    source_id: str
    document_id: str
    original_filename: str
    source_url: str | None = None
    local_path: str
    page_number: int = Field(ge=1)
    text: str
    original_extracted_text: str
    ocr_text: str | None = None
    ocr_status: OcrStatus = OcrStatus.NOT_REQUESTED
    text_diagnostics: TextDiagnostics
    text_quality: TextQuality
    heading: str | None = None
    module_id: str | None = None
    topic_id: str | None = None
    subtopic_id: str | None = None
    content_type: ContentType
    visual_content_present: bool
    visual_reference: str | None = None
    visual_type: VisualType = VisualType.UNKNOWN
    extraction_method: ExtractionMethod = ExtractionMethod.PYMUPDF_TEXT_AND_OBJECT_INVENTORY

    @field_validator("module_id")
    @classmethod
    def module_id_exists(cls, value: str | None) -> str | None:
        if value is not None and get_module(value) is None:
            raise ValueError("Unknown module ID.")
        return value

    @field_validator("topic_id")
    @classmethod
    def topic_id_exists(cls, value: str | None) -> str | None:
        if value is not None and get_topic(value) is None:
            raise ValueError("Unknown topic ID.")
        return value

    @field_validator("subtopic_id")
    @classmethod
    def subtopic_id_exists(cls, value: str | None) -> str | None:
        if value is not None and get_subtopic(value) is None:
            raise ValueError("Unknown subtopic ID.")
        return value

    @model_validator(mode="after")
    def taxonomy_hierarchy_is_consistent(self) -> "IngestedPage":
        if self.topic_id is not None and self.module_id != get_topic(self.topic_id).module_id:
            raise ValueError("topic_id must belong to module_id.")
        if self.subtopic_id is not None:
            topic_id = self.subtopic_id.rsplit("-S", 1)[0]
            if self.topic_id != topic_id:
                raise ValueError("subtopic_id must belong to topic_id.")
        return self


class IngestedDocument(BaseModel):
    source_id: str
    document_id: str
    original_filename: str
    source_url: str | None = None
    local_path: str
    checksum_sha256: str
    page_count: int = Field(ge=1)
    extraction_method: ExtractionMethod = ExtractionMethod.PYMUPDF_TEXT_AND_OBJECT_INVENTORY
    pages: list[IngestedPage]

    @model_validator(mode="after")
    def pages_are_complete_and_ordered(self) -> "IngestedDocument":
        expected = list(range(1, self.page_count + 1))
        if [page.page_number for page in self.pages] != expected:
            raise ValueError("Page records must be complete and ordered.")
        if any(page.document_id != self.document_id for page in self.pages):
            raise ValueError("Every page must belong to this document.")
        return self


def _document_id(source_id: str, original_filename: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", Path(original_filename).stem.lower()).strip("-")
    return f"{source_id.lower()}-{slug}"


def _heading_from_text(text: str) -> str | None:
    for line in (item.strip() for item in text.splitlines()):
        normalized = " ".join(line.split())
        if not normalized or len(normalized) > 120:
            continue
        letters = [character for character in normalized if character.isalpha()]
        is_upper = bool(letters) and sum(character.isupper() for character in letters) / len(letters) >= 0.8
        if re.match(r"^(lecture\s+\d+|chapter\s+\d+)", normalized, flags=re.IGNORECASE) or is_upper:
            return normalized
    return None


def _taxonomy_for_page(filename: str, text: str) -> tuple[str | None, str | None, str | None]:
    """Map only explicit, existing taxonomy concepts; leave uncertain fields empty."""
    lowered_filename = filename.lower()
    lowered_text = text.lower()
    if "lecture2" in lowered_filename or "geometrical" in lowered_filename:
        for token, topic_id in (("ellipse", "M1-T05"), ("parabola", "M1-T05"), ("hyperbola", "M1-T05"), ("involute", "M1-T06"), ("cycloid", "M1-T07"), ("helix", "M1-T08")):
            if token in lowered_text:
                return "M1", topic_id, None
        return "M1", None, None
    if "lecture10" in lowered_filename or "projection_of_solids" in lowered_filename:
        for token, topic_id in (("tetrahedron", "M4-T01"), ("polyhedron", "M4-T01"), ("prism", "M4-T02"), ("pyramid", "M4-T03"), ("cylinder", "M4-T04"), ("cone", "M4-T05")):
            if token in lowered_text:
                return "M4", topic_id, None
        return "M4", None, None
    return None, None, None


def _collection_for_path(source: SourceRecord, local_path: str):
    records = [source.collection] if source.collection is not None else source.collections
    return next((record for record in records if record.local_path == local_path), None)


def _text_diagnostics(text: str, words: list[tuple[float, float, float, float, str, int, int, int]]) -> TextDiagnostics:
    tokens = re.findall(r"\S+", text)
    character_count = len(text)
    word_count = len(tokens)
    one_character_ratio = sum(len(token) == 1 for token in tokens) / word_count if word_count else 0.0
    whitespace_ratio = sum(character.isspace() for character in text) / character_count if character_count else 0.0
    vertical_word_ratio = sum((y1 - y0) > (x1 - x0) * 1.5 for x0, y0, x1, y1, *_ in words) / len(words) if words else 0.0
    average_length = sum(len(token) for token in tokens) / word_count if word_count else 0.0
    if not text.strip():
        quality = TextQuality.EMPTY
    elif one_character_ratio >= 0.35 or (vertical_word_ratio >= 0.55 and word_count <= 25):
        quality = TextQuality.FRAGMENTED
    elif word_count < 8 or character_count < 60:
        quality = TextQuality.SPARSE
    else:
        quality = TextQuality.GOOD
    return TextDiagnostics(
        character_count=character_count,
        word_count=word_count,
        average_fragment_length=round(average_length, 3),
        one_character_fragment_ratio=round(one_character_ratio, 3),
        whitespace_ratio=round(whitespace_ratio, 3),
        vertical_word_ratio=round(vertical_word_ratio, 3),
        meaningful_text_present=word_count >= 3 and quality is not TextQuality.EMPTY,
        text_quality=quality,
    )


def _visual_type(text: str, visual_content_present: bool) -> VisualType:
    if not visual_content_present:
        return VisualType.UNKNOWN
    if not text.strip():
        return VisualType.UNKNOWN
    if re.search(r"\b(prism|pyramid|cylinder|cone|projection|solid|plane|line|curve|scale)\b", text, flags=re.IGNORECASE):
        return VisualType.ENGINEERING_DIAGRAM_CANDIDATE
    return VisualType.MIXED_TEXT_VISUAL


def _ocr_status_for_quality(quality: TextQuality) -> OcrStatus:
    if quality not in {TextQuality.FRAGMENTED, TextQuality.SPARSE}:
        return OcrStatus.NOT_REQUESTED
    return OcrStatus.NOT_USED if importlib.util.find_spec("pytesseract") is not None else OcrStatus.UNAVAILABLE


def ingest_collected_pdf(project_root: Path, source_id: str, local_path: str, registry_path: Path | None = None) -> IngestedDocument:
    """Extract one registry-listed PDF into ordered, provenance-preserving page records."""
    root = project_root.resolve()
    registry = load_source_registry(registry_path or root / "data" / "raw" / "source_registry.json")
    source = next((item for item in registry.sources if item.source_id == source_id), None)
    if source is None:
        raise ValueError(f"Unknown source ID: {source_id}")
    record = _collection_for_path(source, local_path)
    if record is None:
        raise ValueError(f"Path is not registered for source {source_id}: {local_path}")
    if record.file_type.value != ".pdf":
        raise ValueError(f"Registered source file is not a PDF: {local_path}")

    file_path = (root / local_path).resolve()
    if not file_path.is_relative_to(root) or not file_path.is_file():
        raise FileNotFoundError(f"Collected PDF is missing: {file_path}")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Source path is not a PDF: {local_path}")

    document_id = _document_id(source_id, record.original_filename)
    checksum = hashlib.sha256(file_path.read_bytes()).hexdigest()
    pages: list[IngestedPage] = []
    with pymupdf.open(file_path) as pdf:
        for page_index, pdf_page in enumerate(pdf, start=1):
            original_text = pdf_page.get_text("text").strip()
            words = pdf_page.get_text("words")
            diagnostics = _text_diagnostics(original_text, words)
            text = original_text
            heading = _heading_from_text(text)
            image_count = len(pdf_page.get_images(full=True))
            drawing_count = len(pdf_page.get_drawings())
            visual_content_present = bool(image_count or drawing_count)
            visual_reference = f"data/processed/ingestion_prototype/pages/{document_id}-page-{page_index:03d}.png" if visual_content_present else None
            if visual_content_present and text:
                content_type = ContentType.MIXED
            elif visual_content_present:
                content_type = ContentType.VISUAL_REFERENCE
            elif heading and len(text.splitlines()) <= 3:
                content_type = ContentType.HEADING
            else:
                content_type = ContentType.TEXT
            module_id, topic_id, subtopic_id = _taxonomy_for_page(record.original_filename, text)
            pages.append(IngestedPage(
                content_unit_id=f"{document_id}:page:{page_index:03d}",
                source_id=source_id,
                document_id=document_id,
                original_filename=record.original_filename,
                source_url=str(record.original_url) if record.original_url is not None else None,
                local_path=record.local_path,
                page_number=page_index,
                text=text,
                original_extracted_text=original_text,
                ocr_text=None,
                ocr_status=_ocr_status_for_quality(diagnostics.text_quality),
                text_diagnostics=diagnostics,
                text_quality=diagnostics.text_quality,
                heading=heading,
                module_id=module_id,
                topic_id=topic_id,
                subtopic_id=subtopic_id,
                content_type=content_type,
                visual_content_present=visual_content_present,
                visual_reference=visual_reference,
                visual_type=_visual_type(text, visual_content_present),
            ))
    if not pages:
        raise ValueError(f"PDF has no pages: {local_path}")
    return IngestedDocument(
        source_id=source_id,
        document_id=document_id,
        original_filename=record.original_filename,
        source_url=str(record.original_url) if record.original_url is not None else None,
        local_path=record.local_path,
        checksum_sha256=checksum,
        page_count=len(pages),
        pages=pages,
    )


PROTOTYPE_DOCUMENTS = (
    ("S3-B", "data/raw/iitg/lecture_02_geometrical_construction.pdf"),
    ("S3-B", "data/raw/iitg/lecture_10_projection_of_solids.pdf"),
)


def write_ingestion_prototype(project_root: Path, output_directory: Path | None = None) -> list[IngestedDocument]:
    """Ingest only the approved two-document prototype and write deterministic JSON outputs."""
    root = project_root.resolve()
    destination = output_directory or root / "data" / "processed" / "ingestion_prototype"
    destination.mkdir(parents=True, exist_ok=True)
    documents = [ingest_collected_pdf(root, source_id, local_path) for source_id, local_path in PROTOTYPE_DOCUMENTS]
    _render_visual_pages(root, destination, documents)
    for document in documents:
        path = destination / f"{document.document_id}.json"
        path.write_text(json.dumps(document.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    page_lines = [json.dumps(page.model_dump(mode="json"), sort_keys=True) for document in documents for page in document.pages]
    (destination / "pages.jsonl").write_text("\n".join(page_lines) + "\n", encoding="utf-8")
    _write_report(destination, documents)
    return documents


def _render_visual_pages(root: Path, destination: Path, documents: list[IngestedDocument]) -> None:
    pages_directory = destination / "pages"
    pages_directory.mkdir(parents=True, exist_ok=True)
    for document in documents:
        source_path = root / document.local_path
        with pymupdf.open(source_path) as pdf:
            for page in document.pages:
                if page.visual_content_present:
                    image_path = pages_directory / f"{document.document_id}-page-{page.page_number:03d}.png"
                    pdf[page.page_number - 1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).save(image_path)


def _write_report(destination: Path, documents: list[IngestedDocument]) -> None:
    lines = ["# Ingestion Prototype Report", "", "## Scope", "", "Only the approved IIT Guwahati Lecture 2 and Lecture 10 PDFs were processed. No diagram interpretation, embedding, retrieval, or model inference was performed.", "", "## OCR status", "", "Local OCR is unavailable in the current environment. The pipeline records an unavailable fallback status for sparse or fragmented pages and retains the original extracted text unchanged.", "", "## Documents"]
    for document in documents:
        pages_with_text = sum(bool(page.text) for page in document.pages)
        visual_pages = [str(page.page_number) for page in document.pages if page.visual_content_present]
        mappings = sorted({"/".join(value for value in (page.module_id, page.topic_id, page.subtopic_id) if value) for page in document.pages if page.module_id})
        counts = {quality.value: sum(page.text_quality is quality for page in document.pages) for quality in TextQuality}
        no_text = [str(page.page_number) for page in document.pages if page.text_quality is TextQuality.EMPTY]
        rendered = sum(page.visual_reference is not None for page in document.pages)
        lines.extend([
            "",
            f"### {document.original_filename}",
            "",
            f"- Source ID: `{document.source_id}`",
            f"- Pages: {document.page_count}",
            f"- Pages with extracted text: {pages_with_text}",
            f"- Text quality: good {counts['good']}; sparse {counts['sparse']}; fragmented {counts['fragmented']}; empty {counts['empty']}",
            f"- Pages with visual content: {', '.join(visual_pages) if visual_pages else 'none'}",
            f"- Pages with rendered references: {rendered}",
            f"- Taxonomy mappings observed: {', '.join(mappings) if mappings else 'module-level only'}",
            f"- Pages with no extracted text: {', '.join(no_text) if no_text else 'none'}",
        ])
    lines.extend([
        "",
        "## Limitations", "",
        "Visual content preservation does not mean engineering-drawing understanding. A visual classification is structural and deterministic; pages without enough evidence remain `unknown`. Text extraction quality depends on the source PDF text layer. OCR is an optional local fallback architecture and was unavailable for this run.",
        "",
        "## Readiness", "",
        "The refined prototype is ready for review before scaling. Scaling should occur only after provenance, rendered-page, visual-classification, and text-quality checks are accepted for this two-document sample.",
    ])
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
