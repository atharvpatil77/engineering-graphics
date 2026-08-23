import hashlib
from pathlib import Path

import pytest

from engineering_graphics_ai.ingestion.pdf_ingestion import PROTOTYPE_DOCUMENTS, TextQuality, ingest_collected_pdf, write_ingestion_prototype
from engineering_graphics_ai.taxonomy import get_module, get_subtopic, get_topic


PROJECT_ROOT = Path(__file__).parents[1]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prototype_pdfs_ingest_with_provenance_and_stable_ids() -> None:
    before = {local_path: _digest(PROJECT_ROOT / local_path) for _, local_path in PROTOTYPE_DOCUMENTS}
    first_run = [ingest_collected_pdf(PROJECT_ROOT, source_id, local_path) for source_id, local_path in PROTOTYPE_DOCUMENTS]
    second_run = [ingest_collected_pdf(PROJECT_ROOT, source_id, local_path) for source_id, local_path in PROTOTYPE_DOCUMENTS]

    assert [document.document_id for document in first_run] == [document.document_id for document in second_run]
    assert [document.source_id for document in first_run] == ["S3-B", "S3-B"]
    assert [document.page_count for document in first_run] == [31, 40]
    for document in first_run:
        assert [page.page_number for page in document.pages] == list(range(1, document.page_count + 1))
        assert any(page.text for page in document.pages)
        assert all(page.local_path == document.local_path for page in document.pages)
        assert all(page.source_id == "S3-B" for page in document.pages)
        for page in document.pages:
            if page.module_id:
                assert get_module(page.module_id) is not None
            if page.topic_id:
                assert get_topic(page.topic_id) is not None
            if page.subtopic_id:
                assert get_subtopic(page.subtopic_id) is not None
            if page.visual_content_present:
                assert page.visual_reference == f"data/processed/ingestion_prototype/pages/{document.document_id}-page-{page.page_number:03d}.png"
    assert before == {local_path: _digest(PROJECT_ROOT / local_path) for _, local_path in PROTOTYPE_DOCUMENTS}


def test_text_quality_and_visual_preservation_for_known_pages(tmp_path: Path) -> None:
    documents = write_ingestion_prototype(PROJECT_ROOT, tmp_path)
    lecture_2, lecture_10 = documents
    lecture_2_page_10 = lecture_2.pages[9]
    lecture_10_page_20 = lecture_10.pages[19]
    lecture_10_page_40 = lecture_10.pages[39]

    assert lecture_2_page_10.text_quality is TextQuality.GOOD
    assert lecture_10_page_20.text_quality is TextQuality.FRAGMENTED
    assert lecture_10_page_20.visual_content_present
    assert lecture_10_page_20.visual_reference is not None
    assert lecture_10_page_40.text_quality is TextQuality.EMPTY
    assert lecture_10_page_40.visual_content_present
    assert lecture_10_page_40.visual_reference is not None
    for document in documents:
        for page in document.pages:
            if page.visual_reference:
                assert (tmp_path / "pages" / Path(page.visual_reference).name).is_file()


def test_ingestion_fails_cleanly_for_missing_or_non_pdf_registry_paths() -> None:
    with pytest.raises(ValueError, match="not registered"):
        ingest_collected_pdf(PROJECT_ROOT, "S3-B", "data/raw/iitg/missing.pdf")
    with pytest.raises(ValueError, match="not a PDF"):
        ingest_collected_pdf(PROJECT_ROOT, "S5-A", "data/raw/libretexts/introduction_to_engineering_drawing_and_design.html")
