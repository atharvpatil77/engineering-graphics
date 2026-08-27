"""Lightweight precision scoring signals for retrieval disambiguation.

This module provides deterministic, content-driven scoring adjustments that
improve retrieval precision for structurally ambiguous Engineering Graphics
queries. All functions operate exclusively on query text and candidate
KnowledgeUnit content/metadata — zero benchmark question IDs are referenced.

Precision Signal Architecture
==============================

The signals are applied AFTER the CrossEncoder reranker as a final tiebreaker.
The CrossEncoder independently rescores all candidates using cross-attention and
completely overrides pre-reranking ordering, so post-CrossEncoder application is
the correct insertion point for additive precision adjustments.

Pipeline::

    query -> dense retrieval -> hybrid lexical boost -> CrossEncoder -> [precision] -> final

Signal Components
-----------------
1. **Orientation constraints** — Distinguishes HP/VP symmetric inversions
2. **Query intent alignment** — Favors matching knowledge types
3. **Object-relation scoring** — Detects subject/container inversions
4. **Specificity alignment** — Matches query specificity to KU scope

Score Budget (mathematically guaranteed bounds)
-----------------------------------------------
- Orientation:     [-0.15, +0.10]
- Intent:          [-0.08, +0.06]
- Object-relation: [-0.10, +0.06]
- Specificity:     [-0.05, +0.05]
- **Combined:      [-0.38, +0.27]**

These act as tiebreakers on CrossEncoder scores (typically [-5, +10]).
A bonus of ±0.38 can flip rankings only when CrossEncoder scores are
within that margin — i.e., genuinely ambiguous pairs, not clear winners.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Sequence

from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


# ============================================================
# 1. ORIENTATION CONSTRAINT EXTRACTION & MATCHING
# ============================================================

# Canonical reference planes in Engineering Graphics
_PLANES = ("HP", "VP")

# Patterns that describe orientation of an object relative to a reference plane.
# Order matters: longer/more-specific patterns are matched first.
_ORIENTATION_PHRASES: list[tuple[str, str, str]] = [
    # (pattern_text, plane, relationship)
    ("parallel to both hp and vp", "BOTH", "parallel"),
    ("perpendicular to both hp and vp", "BOTH", "perpendicular"),
    ("inclined to both hp and vp", "BOTH", "inclined"),
    ("parallel to the hp", "HP", "parallel"),
    ("parallel to the vp", "VP", "parallel"),
    ("parallel to hp", "HP", "parallel"),
    ("parallel to vp", "VP", "parallel"),
    ("perpendicular to the hp", "HP", "perpendicular"),
    ("perpendicular to the vp", "VP", "perpendicular"),
    ("perpendicular to hp", "HP", "perpendicular"),
    ("perpendicular to vp", "VP", "perpendicular"),
    ("inclined to the hp", "HP", "inclined"),
    ("inclined to the vp", "VP", "inclined"),
    ("inclined to hp", "HP", "inclined"),
    ("inclined to vp", "VP", "inclined"),
]


def extract_orientation_constraints(text: str) -> dict[str, str]:
    """Extract structured orientation constraints from text.

    Returns a mapping of reference plane → relationship, e.g.:
        {"HP": "parallel", "VP": "perpendicular"}

    The representation preserves the directional binding between planes
    and relationships, making HP/VP inversions structurally distinguishable.

    Args:
        text: Query or KU text to extract orientation from.

    Returns:
        Dictionary mapping plane names to their orientation relationships.
        Empty dict if no orientation constraints are found.
    """
    text_lower = text.lower()
    constraints: dict[str, str] = {}

    for phrase, plane, relationship in _ORIENTATION_PHRASES:
        if phrase in text_lower:
            if plane == "BOTH":
                constraints["HP"] = relationship
                constraints["VP"] = relationship
            elif plane not in constraints:
                # First match for this plane wins (more specific patterns first)
                constraints[plane] = relationship

    return constraints


def extract_primary_orientation(candidate: RetrievedChunk) -> dict[str, str]:
    """Extract the PRIMARY orientation of a KnowledgeUnit.

    Unlike raw text extraction, this function is careful to identify the
    dominant/primary orientation of the KU rather than blindly combining
    every orientation phrase from the entire content.

    Strategy:
    1. Extract from title (highest authority — defines what the KU IS about)
    2. If title yields constraints, use those as primary
    3. If title has no constraints, extract from key_concepts
    4. Only fall back to content if title and key_concepts are empty,
       and only use the FIRST orientation phrase found in content
       (not all of them, since content may discuss alternatives)

    Args:
        candidate: The KnowledgeUnit to extract orientation from.

    Returns:
        Primary orientation constraints for this KU.
    """
    # 1. Title is the most authoritative source
    title_constraints = extract_orientation_constraints(candidate.title)
    if title_constraints:
        return title_constraints

    # 2. Key concepts are curated metadata — next best source
    if candidate.key_concepts:
        concepts_text = " ".join(candidate.key_concepts)
        concept_constraints = extract_orientation_constraints(concepts_text)
        if concept_constraints:
            return concept_constraints

    # 3. Content fallback — but only use the FIRST orientation context
    # to avoid combining alternative/contrasting cases described in the text.
    content_lower = candidate.content.lower()
    first_constraint: dict[str, str] = {}
    earliest_pos = len(content_lower) + 1

    for phrase, plane, relationship in _ORIENTATION_PHRASES:
        pos = content_lower.find(phrase)
        if pos != -1 and pos < earliest_pos:
            earliest_pos = pos

    if earliest_pos < len(content_lower) + 1:
        # Extract only from a tight window around the first occurrence.
        # A narrow window (60 chars) avoids pulling in contrasting cases
        # like "if it is parallel to VP..." that may follow.
        window_start = max(0, earliest_pos - 10)
        window_end = min(len(content_lower), earliest_pos + 60)
        window_text = content_lower[window_start:window_end]
        first_constraint = extract_orientation_constraints(window_text)

    return first_constraint


def orientation_match_score(
    query_constraints: dict[str, str],
    candidate_constraints: dict[str, str],
) -> float:
    """Score how well candidate orientation matches query orientation.

    Returns:
        +0.10: Non-empty constraints match exactly
        -0.15: Non-empty constraints contradict (HP/VP inversion)
         0.00: Either side has no constraints (no signal)
    """
    if not query_constraints or not candidate_constraints:
        return 0.0

    # Check each plane that appears in both
    common_planes = set(query_constraints.keys()) & set(candidate_constraints.keys())
    if not common_planes:
        return 0.0

    matches = 0
    mismatches = 0
    for plane in common_planes:
        if query_constraints[plane] == candidate_constraints[plane]:
            matches += 1
        else:
            mismatches += 1

    if mismatches > 0:
        return -0.15
    elif matches > 0:
        return 0.10
    return 0.0


# ============================================================
# 2. QUERY INTENT CLASSIFICATION
# ============================================================

class QueryIntent(str, Enum):
    """Deterministic query intent categories for Engineering Graphics."""
    DEFINITION = "definition"
    PROCEDURE = "procedure"
    COMPARISON = "comparison"
    CALCULATION = "calculation"
    DESCRIPTION = "description"


# Patterns for intent detection — order matters (first match wins)
_COMPARISON_PATTERNS = [
    r"\bcompare\b",
    r"\bdifference between\b",
    r"\bdistinguish\b",
    r"\bdifferences?\b.*\band\b",
    r"\bvs\.?\b",
]

_PROCEDURE_PATTERNS = [
    r"\bhow to construct\b",
    r"\bhow to draw\b",
    r"\bhow to find\b",
    r"\bhow is .* constructed\b",
    r"\bprocedure\b",
    r"\bsteps? to\b",
    r"\bconstruction of\b",
    r"\bconstruct a\b",
    r"\bconstruct the\b",
    r"\bdescribe how to construct\b",
    r"\bdescribe the construction\b",
    r"\bmethod .* construct\b",
]

_CALCULATION_PATTERNS = [
    r"\bcalculate\b",
    r"\bderive the formula\b",
    r"\bderivation of\b",
    r"\bfind the (?:value|angle|length|ratio)\b",
    r"\bwhat is the formula\b",
]

_DEFINITION_PATTERNS = [
    r"\bdefine\b",
    r"\bwhat (?:is|are) (?:the |a |an )?\b",
    r"\bwhat do you mean by\b",
    r"\bexplain (?:the )?(?:concept|meaning|definition|principle)\b",
]


def classify_query_intent(query: str) -> QueryIntent:
    """Classify query intent using conservative deterministic rules.

    Uses first-match-wins priority:
    1. Comparison (explicit comparative language)
    2. Procedure (construction/drawing/step language)
    3. Calculation (derivation/formula language)
    4. Definition (conceptual "what is" without procedural verbs)
    5. Description (fallback — safe default when uncertain)

    Conservative design: when uncertain, returns DESCRIPTION rather than
    forcing an incorrect intent. A false negative (DESCRIPTION) is always
    preferable to a false positive that incorrectly penalizes the right KU.
    """
    q_lower = query.lower()

    # 1. Comparison — most distinctive patterns
    for pattern in _COMPARISON_PATTERNS:
        if re.search(pattern, q_lower):
            return QueryIntent.COMPARISON

    # 2. Procedure — check before definition because "explain how to construct"
    # is procedural even though it contains "explain"
    for pattern in _PROCEDURE_PATTERNS:
        if re.search(pattern, q_lower):
            return QueryIntent.PROCEDURE

    # 3. Calculation — explicit derivation/formula requests
    for pattern in _CALCULATION_PATTERNS:
        if re.search(pattern, q_lower):
            return QueryIntent.CALCULATION

    # 4. Definition — but ONLY if there's no procedural verb hiding
    # "What is the procedure for..." → should NOT be classified as DEFINITION
    has_procedural_verb = bool(re.search(
        r"\b(?:construct|draw|procedure|method|steps?)\b", q_lower
    ))
    if not has_procedural_verb:
        for pattern in _DEFINITION_PATTERNS:
            if re.search(pattern, q_lower):
                return QueryIntent.DEFINITION

    # 5. Fallback — safe default
    return QueryIntent.DESCRIPTION


def intent_alignment_score(
    query_intent: QueryIntent,
    candidate_knowledge_type: str,
) -> float:
    """Score alignment between query intent and candidate knowledge type.

    Returns:
        +0.06: Strong alignment (definition↔definition, procedure↔procedure)
        -0.08: Strong misalignment (definition query retrieves procedure KU)
         0.00: Neutral/uncertain alignment
    """
    kt = candidate_knowledge_type.lower()

    if query_intent == QueryIntent.DEFINITION:
        if kt in ("definition", "concept"):
            return 0.06
        if kt == "procedure":
            return -0.08
        return 0.0

    if query_intent == QueryIntent.PROCEDURE:
        if kt == "procedure":
            return 0.06
        if kt in ("definition", "concept"):
            return -0.04
        return 0.0

    if query_intent == QueryIntent.COMPARISON:
        # Comparison queries benefit from definitions that describe entities
        if kt in ("definition", "concept"):
            return 0.04
        return 0.0

    if query_intent == QueryIntent.CALCULATION:
        if kt in ("procedure", "principle"):
            return 0.04
        return 0.0

    # DESCRIPTION — neutral, no signal
    return 0.0


# ============================================================
# 3. OBJECT-RELATION SCORING
# ============================================================

# Generic patterns for "X inside/in Y" or "X of Y" relationships.
# Capture groups use single-word (\w+) since EG entities are single nouns
# (polygon, circle, pentagon, hexagon, etc.). Multi-word captures cause
# cross-sentence noise like "Circle To" from adjacent sentences.
_RELATION_PATTERNS = [
    # "inscribe/inscribing/inscribed X in/inside/within Y"
    re.compile(
        r"\b(?:inscrib\w*)\s+(?:a\s+|an\s+|the\s+)?(?:\w+\s+)*?(\w+)\s+"
        r"(?:in|inside|within)\s+(?:a\s+|an\s+|the\s+)?(?:\w+\s+)*?(\w+)\b",
        re.IGNORECASE,
    ),
    # "X inscribed in Y"
    re.compile(
        r"\b(\w+)\s+inscribed\s+(?:in|inside|within)\s+"
        r"(?:a\s+|an\s+|the\s+)?(?:\w+\s+)*?(\w+)\b",
        re.IGNORECASE,
    ),
    # "draw/construct X in/inside Y"
    re.compile(
        r"\b(?:draw|construct)\w*\s+(?:a\s+|an\s+|the\s+)?(?:\w+\s+)*?(\w+)\s+"
        r"(?:in|inside|within)\s+(?:a\s+|an\s+|the\s+)?(?:\w+\s+)*?(\w+)\b",
        re.IGNORECASE,
    ),
]

# Method keyword patterns — extract method qualifiers from text
_METHOD_KEYWORD_PATTERN = re.compile(
    r"\b(semicircle|general|four[- ]?cent(?:re|er)|concentric|"
    r"radial[- ]?line|parallel[- ]?line|trapezoid|coordinate|offset)\b"
    r"\s*(?:method|technique|approach|procedure)?",
    re.IGNORECASE,
)


def _extract_relation(text: str) -> tuple[str, str] | None:
    """Extract subject-container relationship from text.

    Returns (subject, container) tuple if a clear relationship is found,
    or None if no reliable relationship can be extracted.
    """
    for pattern in _RELATION_PATTERNS:
        match = pattern.search(text)
        if match:
            subject = match.group(1).strip().lower()
            container = match.group(2).strip().lower()
            # Filter out noise words that aren't real entities
            noise = {"it", "this", "that", "them", "which", "each", "any",
                     "to", "and", "or", "the", "a", "an", "is", "are", "of"}
            if subject not in noise and container not in noise:
                return (subject, container)
    return None


def _extract_method_keywords(text: str) -> set[str]:
    """Extract method qualifier keywords from text."""
    return {m.group(1).lower() for m in _METHOD_KEYWORD_PATTERN.finditer(text)}


def object_relation_score(query: str, candidate: RetrievedChunk) -> float:
    """Score subject/container relationship alignment.

    Detects inversions like "polygon in circle" vs "circle in polygon"
    and method keyword mismatches.

    Returns:
        +0.06: Relationship matches
        -0.10: Relationship is inverted (subject↔container swap)
        +0.05: Method keyword found in candidate title
        -0.05: Different method keyword in query vs candidate title
         0.00: No relationship extractable (safe default)
    """
    score = 0.0

    # Check subject/container inversion
    query_relation = _extract_relation(query)
    if query_relation is not None:
        # Try content first (cleaner verb phrases like "inscribe X in Y"),
        # then title. Avoids title regex matching adjectives as nouns
        # (e.g., "Inscribing a Circle Inside a Regular Polygon" → "Regular").
        candidate_relation = (
            _extract_relation(candidate.content)
            or _extract_relation(candidate.title)
        )
        if candidate_relation is not None:
            q_subj, q_cont = query_relation
            c_subj, c_cont = candidate_relation
            if q_subj == c_subj and q_cont == c_cont:
                score += 0.06
            elif q_subj == c_cont and q_cont == c_subj:
                # Inverted relationship
                score -= 0.10

    # Check method keyword alignment
    query_methods = _extract_method_keywords(query)
    if query_methods:
        title_methods = _extract_method_keywords(candidate.title)
        if title_methods:
            if query_methods & title_methods:
                score += 0.05
            else:
                score -= 0.05

    return max(-0.10, min(0.06, score))  # Clamp to documented range


# ============================================================
# 4. SPECIFICITY ALIGNMENT
# ============================================================

def specificity_alignment_score(query: str, candidate: RetrievedChunk) -> float:
    """Score alignment between query specificity and candidate scope.

    Detects whether the query asks for construction vs definition vs
    derivation and favors candidates whose title/type match.

    Returns score in [-0.05, +0.05].
    """
    q_lower = query.lower()
    title_lower = candidate.title.lower()

    # "construction of X" queries favor KUs with "construction" in title
    if re.search(r"\bconstruction\s+of\b", q_lower):
        if "construction" in title_lower:
            return 0.05
        # Mild penalty if title is clearly about something else
        if any(w in title_lower for w in ("definition", "classification", "types")):
            return -0.03
        return 0.0

    # "define X" / "what is/are X" queries favor definitional KUs
    if re.search(r"\b(?:define|what (?:is|are))\b", q_lower):
        if candidate.knowledge_type in ("definition", "concept"):
            return 0.03
        return 0.0

    # "derivation" / "derive" queries favor mathematical content
    if re.search(r"\b(?:deriv\w+|mathematical)\b", q_lower):
        if re.search(r"\b(?:deriv|formula|cos|sin|ratio|proof)\b", title_lower):
            return 0.05
        return 0.0

    # Queries about specific positions/quadrants
    if re.search(r"\b(?:four\s+quadrants?|(?:1st|2nd|3rd|4th|first|second|third|fourth)\s+quadrant)\b", q_lower):
        if re.search(r"\b(?:quadrant|four)\b", title_lower):
            return 0.05
        return 0.0

    return 0.0


# ============================================================
# 5. MASTER PRECISION BONUS COMBINER
# ============================================================

def compute_precision_bonus(
    query: str,
    candidate: RetrievedChunk,
    *,
    enable_orientation: bool = True,
    enable_intent: bool = True,
    enable_object_relation: bool = True,
    enable_specificity: bool = True,
) -> float:
    """Compute total precision adjustment for a candidate.

    Combines all enabled precision signals into a single additive bonus.
    Individual signals can be toggled for ablation testing.

    Mathematically guaranteed bounds:
        Orientation:      [-0.15, +0.10]
        Intent:           [-0.08, +0.06]
        Object-relation:  [-0.10, +0.06]
        Specificity:      [-0.05, +0.05]
        ================================
        Combined:         [-0.38, +0.27]

    Args:
        query: The user's query string.
        candidate: The retrieved KnowledgeUnit candidate.
        enable_orientation: Enable HP/VP orientation signal.
        enable_intent: Enable query intent alignment signal.
        enable_object_relation: Enable subject/container relation signal.
        enable_specificity: Enable specificity alignment signal.

    Returns:
        Total precision bonus (positive = favor, negative = penalize).
    """
    bonus = 0.0

    if enable_orientation:
        q_orient = extract_orientation_constraints(query)
        c_orient = extract_primary_orientation(candidate)
        bonus += orientation_match_score(q_orient, c_orient)

    if enable_intent:
        q_intent = classify_query_intent(query)
        bonus += intent_alignment_score(q_intent, candidate.knowledge_type)

    if enable_object_relation:
        bonus += object_relation_score(query, candidate)

    if enable_specificity:
        bonus += specificity_alignment_score(query, candidate)

    return bonus
