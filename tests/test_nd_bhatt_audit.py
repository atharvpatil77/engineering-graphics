"""Focused test suite verifying the integrity of the N.D. Bhatt audit, staged candidates, and enrichment records."""

import json
from pathlib import Path
import pytest

from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeType, KnowledgeUnit
from engineering_graphics_ai.taxonomy import get_module, get_subtopic, get_topic

AUDIT_DIR = Path("data/processed/nd_bhatt_audit")
PROCESSED_DIR = Path("data/processed")
KNOWLEDGE_DIR = Path("data/knowledge")
FIGURES_DIR = AUDIT_DIR / "figures"


def test_pdf_metadata_audit_file():
    """Verify that the N.D. Bhatt PDF metadata audit was generated accurately."""
    meta_file = AUDIT_DIR / "pdf_metadata_audit.json"
    assert meta_file.exists(), "pdf_metadata_audit.json must exist."
    with open(meta_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["page_count"] == 738
    assert data["file_size_mb"] > 30.0
    assert data["is_text_selectable"] is True
    assert data["requires_ocr"] is False
    assert data["embedded_images_count"] > 500


def test_page_index_records():
    """Verify that all 738 pages are indexed with complete provenance metadata."""
    index_file = AUDIT_DIR / "page_index.jsonl"
    assert index_file.exists(), "page_index.jsonl must exist."

    records = []
    with open(index_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    assert len(records) == 738
    for rec in records:
        assert rec["source_id"] == "ND_BHATT"
        assert 1 <= rec["pdf_page"] <= 738
        assert "char_count" in rec
        assert "figure_refs" in rec
        assert "example_refs" in rec


def test_chapter_coverage_analysis():
    """Verify that the chapter coverage analysis contains all chapters and valid mappings."""
    cov_file = AUDIT_DIR / "chapter_coverage_analysis.json"
    assert cov_file.exists(), "chapter_coverage_analysis.json must exist."
    with open(cov_file, "r", encoding="utf-8") as f:
        chapters = json.load(f)

    assert len(chapters) == 27
    relevance_categories = {c["relevance_category"] for c in chapters}
    assert relevance_categories.issubset({"A", "B", "C"})

    coverage_statuses = {c["coverage_status"] for c in chapters}
    assert coverage_statuses.issubset({"WELL COVERED", "PARTIALLY COVERED", "NOT COVERED", "OUT OF SCOPE"})


def test_staged_candidates_schema_and_taxonomy():
    """Verify that all 13 staged candidates strictly conform to the KnowledgeUnit schema and taxonomy."""
    cand_file = PROCESSED_DIR / "nd_bhatt_candidates.jsonl"
    assert cand_file.exists(), "nd_bhatt_candidates.jsonl must exist."

    candidates = []
    with open(cand_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                candidates.append(json.loads(line))

    assert len(candidates) == 13, f"Expected 13 staged candidates (6 P0 + 7 P1), found {len(candidates)}"

    for cand in candidates:
        ku = KnowledgeUnit(
            id=cand["id"],
            knowledge_type=KnowledgeType(cand["knowledge_type"]),
            title=cand["title"],
            content=cand["content"],
            module_id=cand.get("module_id"),
            topic_id=cand.get("topic_id"),
            subtopic_id=cand.get("subtopic_id"),
            key_concepts=cand.get("key_concepts", []),
            procedure_steps=cand.get("procedure_steps", []),
            common_mistakes=cand.get("common_mistakes", []),
            visual_reference=cand.get("visual_reference"),
            source_id=cand["source_id"],
            document_id=cand["document_id"],
            content_unit_id=cand["content_unit_id"],
            page_number=cand["page_number"],
        )
        assert ku.module_id is not None
        assert get_module(ku.module_id) is not None
        assert ku.topic_id is not None
        assert get_topic(ku.topic_id) is not None
        assert ku.subtopic_id is not None
        assert get_subtopic(ku.subtopic_id) is not None

        if ku.knowledge_type == KnowledgeType.PROCEDURE:
            assert len(ku.procedure_steps) >= 4, f"{ku.id} procedural steps too short."


def test_enrichment_candidates_link_to_existing_kus():
    """Verify that all 8 enrichment candidates map to existing production KnowledgeUnits."""
    enrich_file = PROCESSED_DIR / "nd_bhatt_enrichment_candidates.jsonl"
    assert enrich_file.exists(), "nd_bhatt_enrichment_candidates.jsonl must exist."

    enrichments = []
    with open(enrich_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                enrichments.append(json.loads(line))

    assert len(enrichments) == 8, f"Expected 8 enrichment candidates, found {len(enrichments)}"

    # Check that target KU IDs exist in production
    production_ids = set()
    for ku_file in KNOWLEDGE_DIR.glob("**/knowledge_units.jsonl"):
        with open(ku_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    production_ids.add(data["id"])

    for enrich in enrichments:
        target_id = enrich["target_ku_id"]
        assert target_id in production_ids, f"Target KU ID {target_id} not found in production corpus."


def test_candidate_validation_report_status():
    """Verify that candidate validation passed with zero errors."""
    val_file = PROCESSED_DIR / "nd_bhatt_candidate_validation.json"
    assert val_file.exists(), "nd_bhatt_candidate_validation.json must exist."

    with open(val_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["validation_passed"] is True
    assert data["error_count"] == 0
    assert data["valid_candidates"] == 13


def test_figure_crops_exist():
    """Verify that cropped diagram plates were generated."""
    assert FIGURES_DIR.exists(), "Figures directory must exist."
    figures = list(FIGURES_DIR.glob("*.png"))
    assert len(figures) == 13, f"Expected 13 cropped figure plates, found {len(figures)}"


def test_production_corpus_remains_frozen():
    """Verify that production knowledge units contain exactly 141 records (128 baseline + 13 Bhatt)."""
    total_kus = 0
    for ku_file in KNOWLEDGE_DIR.glob("**/knowledge_units.jsonl"):
        with open(ku_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total_kus += 1

    assert total_kus == 141, f"Production corpus must contain exactly 141 KUs, found {total_kus}."
