"""Advanced 4-axis spatial drawing-CAD correspondence engine.

Separates:
  - shape_correspondence
  - dimensional_correspondence
  - orientation_correspondence
  - topological_correspondence
  - overall_verdict

Combines topology/feature checks with normalized bidirectional Chamfer contour
distance against derived orthographic projections when available.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

from engineering_graphics_ai.intelligence.correspondence import (
    CorrespondenceConfig,
    compare_2d_and_3d,
)
from engineering_graphics_ai.representation.models import (
    ThreeDRepresentation,
    TwoDRepresentation,
    Verdict,
)


class SpatialCorrespondenceReport(BaseModel):
    """Structured 4-axis correspondence output."""

    shape_correspondence: Verdict
    dimensional_correspondence: Verdict
    orientation_correspondence: Verdict
    topological_correspondence: Verdict
    overall_verdict: Verdict
    best_view_match: str | None = None
    chamfer_distance_norm: float | None = None
    scale_used: float | None = None
    scale_source: str = "UNSPECIFIED"
    evidence: dict[str, Any] = Field(default_factory=dict)
    contradictions: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None


def _sample_segments(segs: list[list[float]], max_pts: int = 200) -> list[tuple[float, float]]:
    if not segs:
        return []
    pts: list[tuple[float, float]] = []
    step = max(1, len(segs) // max(1, max_pts // 2))
    for s in segs[::step]:
        x1, y1, x2, y2 = s
        pts.append((x1, y1))
        pts.append(((x1 + x2) * 0.5, (y1 + y2) * 0.5))
        pts.append((x2, y2))
        if len(pts) >= max_pts:
            break
    return pts


def _normalize_points(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not pts:
        return []
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    return [((p[0] - cx) / span, (p[1] - cy) / span) for p in pts]


def normalized_chamfer_distance(
    segs_a: list[list[float]],
    segs_b: list[list[float]],
    rotate_deg: float = 0.0,
) -> float | None:
    """Compute symmetric normalized Chamfer distance in [0, sqrt(2)] between two 2D contours."""
    pa = _normalize_points(_sample_segments(segs_a, max_pts=160))
    pb_raw = _normalize_points(_sample_segments(segs_b, max_pts=160))
    if len(pa) < 4 or len(pb_raw) < 4:
        return None

    rad = math.radians(rotate_deg)
    c, s = math.cos(rad), math.sin(rad)
    pb = [(x * c - y * s, x * s + y * c) for x, y in pb_raw]

    def _mean_nn(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> float:
        total = 0.0
        for x, y in src:
            best = min((x - u) ** 2 + (y - v) ** 2 for u, v in dst)
            total += math.sqrt(best)
        return total / len(src)

    return round(0.5 * (_mean_nn(pa, pb) + _mean_nn(pb, pa)), 5)


def compare_spatial_4axis(
    cad_2d: TwoDRepresentation,
    cad_3d: ThreeDRepresentation,
    projected_views: dict[str, list[list[float]]] | None = None,
    config: CorrespondenceConfig | None = None,
) -> SpatialCorrespondenceReport:
    """Evaluate shape, dimensional, orientation, and topological correspondence separately."""
    cfg = config or CorrespondenceConfig(variant="spatial_orientation", enable_scale_estimation=True)
    base_rep = compare_2d_and_3d(cad_2d, cad_3d, config=cfg)

    contradictions: list[str] = list(base_rep.contradictions)

    # 1. Dimensional correspondence: ONLY decidable when independent 2D DIMENSIONS exist!
    dim_check = next((c for c in base_rep.checks if c.check_id == "CM-DIM-001"), None)
    if not cad_2d.dimensions_mm:
        dimensional = Verdict.UNDETERMINED
    elif dim_check is not None:
        dimensional = dim_check.verdict
    else:
        dimensional = Verdict.UNDETERMINED

    # 2. Topological correspondence: check hole/cylinder counts & planar presence
    c2_diams = sorted(set(round(c.diameter, 2) for c in cad_2d.circles))
    c3_diams = sorted(set(round(c.diameter, 2) for c in cad_3d.cylinders))
    if cad_3d.format == "STEP" and c2_diams and not c3_diams:
        topological = Verdict.MISMATCH
        contradictions.append("Topological mismatch: 2D circular features present with 0 3D cylindrical surfaces.")
    elif base_rep.overall_verdict == Verdict.MATCH:
        topological = Verdict.MATCH
    elif base_rep.overall_verdict == Verdict.MISMATCH:
        topological = Verdict.MISMATCH
    else:
        topological = Verdict.UNDETERMINED

    # 3. Shape & Orientation correspondence evaluated strictly on non-dimensional geometry checks
    geom_checks = [c for c in base_rep.checks if c.check_id != "CM-DIM-001"]
    if any(c.is_contradiction for c in geom_checks):
        shape = Verdict.MISMATCH
    elif any(c.is_strong_check and c.verdict == Verdict.MATCH for c in geom_checks):
        shape = Verdict.MATCH
    else:
        shape = Verdict.UNDETERMINED
    orientation = Verdict.UNDETERMINED
    best_view: str | None = None
    best_chamfer: float | None = None

    dxf_segs = [[l.x1, l.y1, l.x2, l.y2] for l in cad_2d.lines]
    if projected_views and dxf_segs:
        for vname, psegs in projected_views.items():
            for angle in (0.0, 90.0, 180.0, 270.0):
                d = normalized_chamfer_distance(dxf_segs, psegs, rotate_deg=angle)
                if d is not None and (best_chamfer is None or d < best_chamfer):
                    best_chamfer = d
                    best_view = f"{vname}@{int(angle)}deg"
        if best_chamfer is not None:
            if best_chamfer <= 0.08:
                orientation = Verdict.MATCH
                if shape == Verdict.UNDETERMINED:
                    shape = Verdict.MATCH
            elif best_chamfer >= 0.25:
                orientation = Verdict.MISMATCH
                contradictions.append(f"Normalized Chamfer contour distance too large ({best_chamfer:.3f} >= 0.25).")
                shape = Verdict.MISMATCH
            else:
                orientation = Verdict.UNDETERMINED

    # 4. Overall verdict combines all 4 axes with strict contradiction veto
    axes = [shape, dimensional, orientation, topological]
    if Verdict.MISMATCH in axes:
        overall = Verdict.MISMATCH
    elif shape == Verdict.MATCH and (topological == Verdict.MATCH or orientation == Verdict.MATCH):
        overall = Verdict.MATCH
    else:
        overall = Verdict.UNDETERMINED

    return SpatialCorrespondenceReport(
        shape_correspondence=shape,
        dimensional_correspondence=dimensional,
        orientation_correspondence=orientation,
        topological_correspondence=topological,
        overall_verdict=overall,
        best_view_match=best_view,
        chamfer_distance_norm=best_chamfer,
        scale_used=base_rep.scale_used,
        scale_source=base_rep.scale_source,
        evidence={
            "base_variant": base_rep.variant,
            "check_count": len(base_rep.checks),
            "lateral_match_count": len(base_rep.lateral_matches),
            "has_explicit_dimensions": bool(cad_2d.dimensions_mm),
            "projection_views_evaluated": list(projected_views.keys()) if projected_views else [],
        },
        contradictions=list(dict.fromkeys(contradictions)),
        abstention_reason=(
            None if overall != Verdict.UNDETERMINED else (base_rep.abstention_reason or "Insufficient unambiguous spatial/dimensional evidence.")
        ),
    )
