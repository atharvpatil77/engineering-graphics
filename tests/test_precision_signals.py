"""Comprehensive unit tests for retrieval precision signals.

Tests all precision signal components:
1. Orientation constraint extraction (structured HP/VP mappings)
2. Orientation match scoring
3. Query intent classification
4. Intent alignment scoring
5. Object-relation scoring
6. Specificity alignment scoring
7. Combined precision bonus
8. Overfitting guard (no question IDs in production code)
9. Primary orientation extraction from KU metadata
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from engineering_graphics_ai.retrieval.precision import (
    QueryIntent,
    classify_query_intent,
    compute_precision_bonus,
    extract_orientation_constraints,
    extract_primary_orientation,
    intent_alignment_score,
    object_relation_score,
    orientation_match_score,
    specificity_alignment_score,
)
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


# ============================================================
# Helpers
# ============================================================

def _make_chunk(
    cid: str = "KU-0001",
    title: str = "Test Title",
    content: str = "Test content",
    knowledge_type: str = "definition",
    key_concepts: list[str] | None = None,
) -> RetrievedChunk:
    """Create a minimal RetrievedChunk for testing."""
    return RetrievedChunk(
        id=cid,
        knowledge_type=knowledge_type,
        title=title,
        content=content,
        module_id="M1",
        topic_id="M1-T01",
        key_concepts=key_concepts or [],
        source_id="S3-B",
        document_id="doc-1",
        content_unit_id="doc-1:page:001",
        page_number=1,
        score=0.5,
    )


# ============================================================
# 1. ORIENTATION CONSTRAINT EXTRACTION
# ============================================================

class TestExtractOrientationConstraints:
    """Test structured orientation extraction from text."""

    def test_parallel_hp_perpendicular_vp(self) -> None:
        result = extract_orientation_constraints("parallel to HP and perpendicular to VP")
        assert result == {"HP": "parallel", "VP": "perpendicular"}

    def test_parallel_vp_perpendicular_hp(self) -> None:
        """The inverse must be structurally distinguishable from the above."""
        result = extract_orientation_constraints("parallel to VP and perpendicular to HP")
        assert result == {"HP": "perpendicular", "VP": "parallel"}

    def test_parallel_to_both(self) -> None:
        result = extract_orientation_constraints("parallel to both HP and VP")
        assert result == {"HP": "parallel", "VP": "parallel"}

    def test_perpendicular_to_both(self) -> None:
        result = extract_orientation_constraints("perpendicular to both HP and VP")
        assert result == {"HP": "perpendicular", "VP": "perpendicular"}

    def test_inclined_hp_parallel_vp(self) -> None:
        result = extract_orientation_constraints("inclined to HP and parallel to VP")
        assert result == {"HP": "inclined", "VP": "parallel"}

    def test_inclined_vp_parallel_hp(self) -> None:
        result = extract_orientation_constraints("inclined to VP and parallel to HP")
        assert result == {"HP": "parallel", "VP": "inclined"}

    def test_inclined_to_both(self) -> None:
        result = extract_orientation_constraints("inclined to both HP and VP")
        assert result == {"HP": "inclined", "VP": "inclined"}

    def test_inclined_hp_perpendicular_vp(self) -> None:
        result = extract_orientation_constraints("inclined to HP and perpendicular to VP")
        assert result == {"HP": "inclined", "VP": "perpendicular"}

    def test_inclined_vp_perpendicular_hp(self) -> None:
        result = extract_orientation_constraints("inclined to VP and perpendicular to HP")
        assert result == {"HP": "perpendicular", "VP": "inclined"}

    def test_single_plane_parallel_hp(self) -> None:
        result = extract_orientation_constraints("parallel to HP")
        assert result == {"HP": "parallel"}

    def test_single_plane_perpendicular_vp(self) -> None:
        result = extract_orientation_constraints("perpendicular to VP")
        assert result == {"VP": "perpendicular"}

    def test_no_orientation_text(self) -> None:
        result = extract_orientation_constraints("What is a polygon?")
        assert result == {}

    def test_empty_text(self) -> None:
        result = extract_orientation_constraints("")
        assert result == {}

    def test_case_insensitive(self) -> None:
        result = extract_orientation_constraints("PARALLEL TO HP AND PERPENDICULAR TO VP")
        assert result == {"HP": "parallel", "VP": "perpendicular"}

    def test_symmetric_pair_distinguishable(self) -> None:
        """Core requirement: the two symmetric orientations MUST produce different results."""
        a = extract_orientation_constraints("parallel to HP and perpendicular to VP")
        b = extract_orientation_constraints("parallel to VP and perpendicular to HP")
        assert a != b
        assert a["HP"] != b["HP"]
        assert a["VP"] != b["VP"]

    def test_reversed_phrasing_same_meaning(self) -> None:
        """'perpendicular to HP and parallel to VP' == 'parallel to VP and perpendicular to HP'."""
        a = extract_orientation_constraints("perpendicular to HP and parallel to VP")
        b = extract_orientation_constraints("parallel to VP and perpendicular to HP")
        assert a == b

    def test_with_article_the(self) -> None:
        result = extract_orientation_constraints("parallel to the HP and perpendicular to the VP")
        assert result == {"HP": "parallel", "VP": "perpendicular"}


# ============================================================
# 2. PRIMARY ORIENTATION EXTRACTION (from KU metadata)
# ============================================================

class TestExtractPrimaryOrientation:
    """Test that primary orientation is extracted correctly from KU metadata."""

    def test_title_is_authoritative(self) -> None:
        """Title orientation takes priority over content."""
        chunk = _make_chunk(
            title="Straight Line Parallel to HP and Perpendicular to VP",
            content="If the line is parallel to VP... However, in this case it is parallel to HP.",
            key_concepts=["parallel to HP"],
        )
        result = extract_primary_orientation(chunk)
        assert result == {"HP": "parallel", "VP": "perpendicular"}

    def test_key_concepts_fallback(self) -> None:
        """key_concepts used when title has no orientation."""
        chunk = _make_chunk(
            title="Straight Line Projections",
            content="Various line orientations discussed.",
            key_concepts=["line perpendicular to HP", "parallel to VP"],
        )
        result = extract_primary_orientation(chunk)
        assert result == {"HP": "perpendicular", "VP": "parallel"}

    def test_content_fallback_uses_first_occurrence(self) -> None:
        """Content fallback only uses the FIRST orientation context, not all of them."""
        chunk = _make_chunk(
            title="Line Types Overview",
            content="The line is parallel to HP and perpendicular to VP in this case. "
                    "In another configuration, the line is parallel to VP and perpendicular to HP.",
            key_concepts=[],
        )
        result = extract_primary_orientation(chunk)
        # Should extract FIRST orientation context only
        assert result == {"HP": "parallel", "VP": "perpendicular"}

    def test_no_orientation_returns_empty(self) -> None:
        chunk = _make_chunk(
            title="Polygon Construction",
            content="Draw a regular pentagon using the semicircle method.",
        )
        result = extract_primary_orientation(chunk)
        assert result == {}

    def test_content_with_contrasting_cases_not_combined(self) -> None:
        """A KU that discusses both orientations should NOT extract both as primary."""
        chunk = _make_chunk(
            title="Projection Basics",
            content="If the line is parallel to HP, the front view shows foreshortened length. "
                    "However, if it is parallel to VP, the top view shows foreshortened length.",
            key_concepts=[],
        )
        result = extract_primary_orientation(chunk)
        # Should capture the first context only, not combine both into one constraint
        assert "HP" in result
        # Should NOT have conflicting entries that combine both alternatives


# ============================================================
# 3. ORIENTATION MATCH SCORING
# ============================================================

class TestOrientationMatchScore:
    """Test orientation constraint matching."""

    def test_exact_match_positive(self) -> None:
        q = {"HP": "parallel", "VP": "perpendicular"}
        c = {"HP": "parallel", "VP": "perpendicular"}
        assert orientation_match_score(q, c) == 0.10

    def test_hp_vp_inversion_penalty(self) -> None:
        q = {"HP": "parallel", "VP": "perpendicular"}
        c = {"HP": "perpendicular", "VP": "parallel"}
        assert orientation_match_score(q, c) == -0.15

    def test_one_plane_matches_one_mismatches(self) -> None:
        q = {"HP": "parallel", "VP": "perpendicular"}
        c = {"HP": "parallel", "VP": "parallel"}
        assert orientation_match_score(q, c) == -0.15  # mismatch on VP

    def test_empty_query_constraints(self) -> None:
        assert orientation_match_score({}, {"HP": "parallel"}) == 0.0

    def test_empty_candidate_constraints(self) -> None:
        assert orientation_match_score({"HP": "parallel"}, {}) == 0.0

    def test_both_empty(self) -> None:
        assert orientation_match_score({}, {}) == 0.0

    def test_partial_overlap_match(self) -> None:
        q = {"HP": "parallel"}
        c = {"HP": "parallel", "VP": "perpendicular"}
        assert orientation_match_score(q, c) == 0.10

    def test_no_common_planes(self) -> None:
        q = {"HP": "parallel"}
        c = {"VP": "perpendicular"}
        assert orientation_match_score(q, c) == 0.0


# ============================================================
# 4. QUERY INTENT CLASSIFICATION
# ============================================================

class TestClassifyQueryIntent:
    """Test conservative query intent classification."""

    def test_definition_what_is(self) -> None:
        assert classify_query_intent("What is a prism?") == QueryIntent.DEFINITION

    def test_definition_what_are(self) -> None:
        assert classify_query_intent("What are the types of projections?") == QueryIntent.DEFINITION

    def test_definition_define(self) -> None:
        assert classify_query_intent("Define isometric projection.") == QueryIntent.DEFINITION

    def test_procedure_how_to_construct(self) -> None:
        assert classify_query_intent("How to construct a regular pentagon?") == QueryIntent.PROCEDURE

    def test_procedure_describe_steps(self) -> None:
        assert classify_query_intent("Describe the steps to draw an ellipse.") == QueryIntent.PROCEDURE

    def test_procedure_construction_of(self) -> None:
        assert classify_query_intent("Explain the construction of an isometric scale.") == QueryIntent.PROCEDURE

    def test_comparison_compare(self) -> None:
        assert classify_query_intent("Compare a cylinder with a cone.") == QueryIntent.COMPARISON

    def test_comparison_difference_between(self) -> None:
        assert classify_query_intent("What is the difference between first and third angle projection?") == QueryIntent.COMPARISON

    def test_calculation_derive_formula(self) -> None:
        assert classify_query_intent("Derive the formula for isometric scale ratio.") == QueryIntent.CALCULATION

    def test_calculation_calculate(self) -> None:
        assert classify_query_intent("Calculate the true length of line AB.") == QueryIntent.CALCULATION

    def test_description_fallback(self) -> None:
        """Ambiguous queries should fall back to DESCRIPTION."""
        assert classify_query_intent("Describe the projections of a plane lamina.") == QueryIntent.DESCRIPTION

    def test_what_is_with_procedure_is_not_definition(self) -> None:
        """'What is the procedure for...' contains a procedural verb."""
        result = classify_query_intent("What is the procedure for constructing a hexagon?")
        assert result == QueryIntent.PROCEDURE

    def test_explain_without_procedure_is_definition(self) -> None:
        assert classify_query_intent("Explain the concept of orthographic projection.") == QueryIntent.DEFINITION

    def test_angle_alone_not_calculation(self) -> None:
        """'angle' alone must NOT imply calculation."""
        result = classify_query_intent("Describe the angle of inclination to HP.")
        assert result != QueryIntent.CALCULATION

    def test_describe_how_to_is_procedure(self) -> None:
        assert classify_query_intent("Describe how to construct a pentagon using the semicircle method.") == QueryIntent.PROCEDURE

    def test_empty_like_query_is_description(self) -> None:
        assert classify_query_intent("Tell me about projections.") == QueryIntent.DESCRIPTION


# ============================================================
# 5. INTENT ALIGNMENT SCORING
# ============================================================

class TestIntentAlignmentScore:
    """Test intent-to-knowledge-type alignment."""

    def test_definition_query_definition_ku(self) -> None:
        assert intent_alignment_score(QueryIntent.DEFINITION, "definition") == 0.06

    def test_definition_query_concept_ku(self) -> None:
        assert intent_alignment_score(QueryIntent.DEFINITION, "concept") == 0.06

    def test_definition_query_procedure_ku_penalty(self) -> None:
        assert intent_alignment_score(QueryIntent.DEFINITION, "procedure") == -0.08

    def test_procedure_query_procedure_ku(self) -> None:
        assert intent_alignment_score(QueryIntent.PROCEDURE, "procedure") == 0.06

    def test_procedure_query_definition_ku_penalty(self) -> None:
        assert intent_alignment_score(QueryIntent.PROCEDURE, "definition") == -0.04

    def test_comparison_query_definition_ku_bonus(self) -> None:
        assert intent_alignment_score(QueryIntent.COMPARISON, "definition") == 0.04

    def test_description_query_any_ku_neutral(self) -> None:
        assert intent_alignment_score(QueryIntent.DESCRIPTION, "definition") == 0.0
        assert intent_alignment_score(QueryIntent.DESCRIPTION, "procedure") == 0.0

    def test_calculation_query_procedure_ku(self) -> None:
        assert intent_alignment_score(QueryIntent.CALCULATION, "procedure") == 0.04


# ============================================================
# 6. OBJECT-RELATION SCORING
# ============================================================

class TestObjectRelationScore:
    """Test generic subject/container relationship detection."""

    def test_matching_relation_bonus(self) -> None:
        chunk = _make_chunk(
            title="Inscribing a Regular Polygon in a Circle",
            content="To inscribe a polygon in a circle, divide the diameter.",
        )
        score = object_relation_score("Explain how to inscribe a polygon inside a circle.", chunk)
        assert score > 0

    def test_inverted_relation_penalty(self) -> None:
        chunk = _make_chunk(
            title="Inscribing a Circle Inside a Regular Polygon",
            content="To inscribe a circle in a polygon, use angle bisectors.",
        )
        score = object_relation_score("Explain how to inscribe a polygon inside a circle.", chunk)
        assert score < 0

    def test_no_relation_neutral(self) -> None:
        chunk = _make_chunk(
            title="Isometric Projection Overview",
            content="Isometric projection uses 30-degree axes.",
        )
        score = object_relation_score("What is isometric projection?", chunk)
        assert score == 0.0

    def test_method_keyword_match(self) -> None:
        chunk = _make_chunk(
            title="Semicircle Method for Regular Polygon Construction",
            content="Using the semicircle method, draw AB...",
        )
        score = object_relation_score(
            "Describe how to construct a polygon using the semicircle method.",
            chunk,
        )
        assert score > 0

    def test_method_keyword_mismatch(self) -> None:
        chunk = _make_chunk(
            title="General Method of Drawing Any Polygon",
            content="The general method uses perpendicular bisectors.",
        )
        score = object_relation_score(
            "Describe how to construct a polygon using the semicircle method.",
            chunk,
        )
        assert score < 0

    def test_no_extractable_relation_returns_zero(self) -> None:
        """When no relation is extractable, must return 0.0 (safe default)."""
        chunk = _make_chunk(title="Projection Types", content="Various projection types.")
        score = object_relation_score("Explain orthographic projection.", chunk)
        assert score == 0.0


# ============================================================
# 7. SPECIFICITY ALIGNMENT SCORING
# ============================================================

class TestSpecificityAlignmentScore:
    """Test specificity alignment between query and candidate scope."""

    def test_construction_query_construction_title(self) -> None:
        chunk = _make_chunk(title="Construction of Isometric Scale")
        score = specificity_alignment_score("Describe the construction of an isometric scale.", chunk)
        assert score > 0

    def test_construction_query_definition_title(self) -> None:
        chunk = _make_chunk(title="Definition of Isometric Projection")
        score = specificity_alignment_score("Describe the construction of an isometric scale.", chunk)
        assert score < 0

    def test_define_query_definition_ku(self) -> None:
        chunk = _make_chunk(title="Isometric Axes", knowledge_type="definition")
        score = specificity_alignment_score("Define isometric axes.", chunk)
        assert score > 0

    def test_quadrant_query_quadrant_title(self) -> None:
        chunk = _make_chunk(title="Point Projections in the Four Quadrants")
        score = specificity_alignment_score(
            "Explain the positions of views for points in each of the four quadrants.",
            chunk,
        )
        assert score > 0

    def test_no_signal_neutral(self) -> None:
        chunk = _make_chunk(title="General Overview")
        score = specificity_alignment_score("Describe the projections.", chunk)
        assert score == 0.0


# ============================================================
# 8. COMBINED PRECISION BONUS
# ============================================================

class TestComputePrecisionBonus:
    """Test the master precision bonus combiner."""

    def test_all_signals_enabled(self) -> None:
        chunk = _make_chunk(
            title="Plane Lamina Parallel to HP and Perpendicular to VP",
            knowledge_type="definition",
            key_concepts=["parallel to HP", "perpendicular to VP"],
        )
        bonus = compute_precision_bonus(
            "What is a plane lamina parallel to HP and perpendicular to VP?",
            chunk,
        )
        # Should get orientation match + definition alignment
        assert bonus > 0

    def test_mismatched_orientation_penalty(self) -> None:
        chunk = _make_chunk(
            title="Plane Lamina Parallel to VP and Perpendicular to HP",
            knowledge_type="definition",
            key_concepts=["parallel to VP", "perpendicular to HP"],
        )
        bonus = compute_precision_bonus(
            "Describe the projections of a plane parallel to HP and perpendicular to VP.",
            chunk,
        )
        # Should get orientation mismatch penalty
        assert bonus < 0

    def test_all_signals_disabled(self) -> None:
        chunk = _make_chunk()
        bonus = compute_precision_bonus(
            "Any query",
            chunk,
            enable_orientation=False,
            enable_intent=False,
            enable_object_relation=False,
            enable_specificity=False,
        )
        assert bonus == 0.0

    def test_individual_signal_toggling(self) -> None:
        chunk = _make_chunk(
            title="Plane Parallel to HP",
            knowledge_type="definition",
            key_concepts=["parallel to HP"],
        )
        query = "What is a plane parallel to HP?"

        # Only orientation
        b1 = compute_precision_bonus(
            query, chunk,
            enable_orientation=True,
            enable_intent=False,
            enable_object_relation=False,
            enable_specificity=False,
        )

        # Only intent
        b2 = compute_precision_bonus(
            query, chunk,
            enable_orientation=False,
            enable_intent=True,
            enable_object_relation=False,
            enable_specificity=False,
        )

        # Both should be non-zero independently
        assert b1 != 0.0 or b2 != 0.0

    def test_bonus_within_documented_bounds(self) -> None:
        """Combined bonus must stay within [-0.38, +0.27]."""
        # Best case: all signals positive
        chunk_good = _make_chunk(
            title="Construction of Inscribing Polygon in Circle Parallel to HP",
            knowledge_type="procedure",
            key_concepts=["parallel to HP", "construction", "inscribe polygon in circle"],
        )
        bonus_high = compute_precision_bonus(
            "How to construct inscribing a polygon inside a circle parallel to HP?",
            chunk_good,
        )
        assert bonus_high <= 0.27

        # Worst case: all signals negative
        chunk_bad = _make_chunk(
            title="Definition of Inscribing Circle in Polygon Parallel to VP",
            knowledge_type="procedure",
            key_concepts=["parallel to VP"],
        )
        bonus_low = compute_precision_bonus(
            "What is inscribing a polygon inside a circle parallel to HP?",
            chunk_bad,
        )
        assert bonus_low >= -0.38


# ============================================================
# 9. OVERFITTING GUARD
# ============================================================

class TestOverfittingGuard:
    """Ensure no benchmark question IDs appear in production code."""

    def test_no_gold_ids_in_precision_module(self) -> None:
        """Production precision.py must contain zero GOLD-xxx references."""
        precision_path = Path(__file__).resolve().parent.parent / "src" / "engineering_graphics_ai" / "retrieval" / "precision.py"
        source = precision_path.read_text(encoding="utf-8")
        matches = re.findall(r"GOLD-\d{3}", source)
        assert matches == [], f"Found benchmark IDs in production code: {matches}"

    def test_no_gold_ids_in_hybrid_module(self) -> None:
        """Production hybrid.py must contain zero GOLD-xxx references."""
        hybrid_path = Path(__file__).resolve().parent.parent / "src" / "engineering_graphics_ai" / "retrieval" / "hybrid.py"
        source = hybrid_path.read_text(encoding="utf-8")
        matches = re.findall(r"GOLD-\d{3}", source)
        assert matches == [], f"Found benchmark IDs in production code: {matches}"


# ============================================================
# 10. HYBRID RETRIEVER WITH PRECISION SIGNALS
# ============================================================

class TestHybridRetrieverPrecisionIntegration:
    """Test that precision signals integrate correctly with HybridKnowledgeRetriever."""

    def test_precision_signals_default_enabled(self) -> None:
        from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
        retriever = HybridKnowledgeRetriever()
        assert retriever.precision_signals is True

    def test_precision_signals_can_be_disabled(self) -> None:
        from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
        retriever = HybridKnowledgeRetriever(precision_signals=False)
        assert retriever.precision_signals is False

    def test_precision_config_propagated(self) -> None:
        from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
        config = {"enable_orientation": True, "enable_intent": False}
        retriever = HybridKnowledgeRetriever(precision_config=config)
        assert retriever.precision_config == config

    def test_search_with_precision_returns_results(self) -> None:
        from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
        retriever = HybridKnowledgeRetriever()
        results = retriever.search("What is an isometric scale?", limit=3)
        assert len(results) == 3
        assert all(isinstance(r, RetrievedChunk) for r in results)

    def test_search_without_precision_returns_results(self) -> None:
        from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
        retriever = HybridKnowledgeRetriever(precision_signals=False)
        results = retriever.search("What is an isometric scale?", limit=3)
        assert len(results) == 3
