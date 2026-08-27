"""Reproducible audit and extraction index script for N.D. Bhatt Engineering Drawing."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
import pymupdf


PDF_PATH = Path("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
OUTPUT_DIR = Path("data/processed/nd_bhatt_audit")


@dataclass
class PDFMetadataAudit:
    file_path: str
    file_size_bytes: int
    file_size_mb: float
    page_count: int
    metadata: dict[str, str]
    is_text_selectable: bool
    requires_ocr: bool
    embedded_images_count: int
    toc_entries_count: int
    toc_sample: list[list]


@dataclass
class PageIndexRecord:
    source_id: str
    book_title: str
    pdf_page: int
    printed_page: str | None
    char_count: int
    word_count: int
    has_text: bool
    image_count: int
    chapter_num: int | None
    chapter_title: str | None
    section_titles: list[str]
    figure_refs: list[str]
    example_refs: list[str]
    sample_text: str


def inspect_source_pdf(pdf_path: Path) -> tuple[PDFMetadataAudit, list[PageIndexRecord], list[dict]]:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    file_size = pdf_path.stat().st_size
    doc = pymupdf.open(str(pdf_path))
    page_count = len(doc)
    meta = doc.metadata or {}
    toc = doc.get_toc() or []

    total_text_chars = 0
    total_images = 0
    pages_with_text = 0

    page_records: list[PageIndexRecord] = []

    current_chapter_num: int | None = None
    current_chapter_title: str | None = None

    for page_idx in range(page_count):
        page = doc[page_idx]
        text = page.get_text() or ""
        char_count = len(text)
        words = text.split()
        word_count = len(words)
        images = page.get_images()
        image_count = len(images)

        total_text_chars += char_count
        total_images += image_count
        if char_count > 50:
            pages_with_text += 1

        chap_match = re.search(r"(?:CHAPTER|Chapter)\s+([0-9IVXLCDM]+)[\s\:\.\-]+([^\n\r]+)", text)
        if chap_match:
            try:
                current_chapter_num = int(chap_match.group(1))
            except ValueError:
                current_chapter_num = None
            current_chapter_title = chap_match.group(2).strip()

        figures = list(set(re.findall(r"(?:(?:FIG|Fig|Figure|FIGURE)\.?\s*[0-9]+[\-\.][0-9]+[a-zA-Z]?)", text)))
        examples = list(set(re.findall(r"(?:(?:Problem|Example|Exercise|PROBLEM|EXAMPLE)\s*[0-9]+(?:[\-\.][0-9]+)?)", text)))
        sections = list(set(re.findall(r"(?:^[0-9]+[\-\.][0-9]+\.?\s+[A-Z\s\-]{3,40})", text, flags=re.MULTILINE)))
        sections = [s.strip() for s in sections]

        printed_page = None
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            if lines[0].isdigit():
                printed_page = lines[0]
            elif lines[-1].isdigit():
                printed_page = lines[-1]

        record = PageIndexRecord(
            source_id="ND_BHATT",
            book_title="Elementary Engineering Drawing (Plane and Solid Geometry)",
            pdf_page=page_idx + 1,
            printed_page=printed_page,
            char_count=char_count,
            word_count=word_count,
            has_text=char_count > 30,
            image_count=image_count,
            chapter_num=current_chapter_num,
            chapter_title=current_chapter_title,
            section_titles=sections[:5],
            figure_refs=sorted(figures),
            example_refs=sorted(examples),
            sample_text=text[:300].replace("\n", " ").strip(),
        )
        page_records.append(record)

    is_text_selectable = pages_with_text > (page_count * 0.8)
    requires_ocr = not is_text_selectable

    audit_meta = PDFMetadataAudit(
        file_path=str(pdf_path),
        file_size_bytes=file_size,
        file_size_mb=round(file_size / (1024 * 1024), 2),
        page_count=page_count,
        metadata={k: str(v) for k, v in meta.items()},
        is_text_selectable=is_text_selectable,
        requires_ocr=requires_ocr,
        embedded_images_count=total_images,
        toc_entries_count=len(toc),
        toc_sample=toc[:20],
    )

    doc.close()
    return audit_meta, page_records, toc


def run_audit() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Auditing {PDF_PATH}...")
    audit_meta, page_records, toc = inspect_source_pdf(PDF_PATH)

    with open(OUTPUT_DIR / "pdf_metadata_audit.json", "w", encoding="utf-8") as f:
        json.dump(asdict(audit_meta), f, indent=2)

    with open(OUTPUT_DIR / "toc.json", "w", encoding="utf-8") as f:
        json.dump(toc, f, indent=2)

    with open(OUTPUT_DIR / "page_index.jsonl", "w", encoding="utf-8") as f:
        for rec in page_records:
            f.write(json.dumps(asdict(rec)) + "\n")

    print(f"Audit complete: {len(page_records)} pages indexed to {OUTPUT_DIR}")


if __name__ == "__main__":
    run_audit()
