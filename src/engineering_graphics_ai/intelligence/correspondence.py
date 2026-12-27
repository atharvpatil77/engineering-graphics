"""Configurable cross-modal 2D-3D engineering correspondence engine.

Implements five experimental aggregation/feature variants supporting the
research progression across historical Phases 7, 8, and 9:
  1. ``count_baseline``: Naive primitive-count comparison baseline.
  2. ``conservative``: Historical Phase 7 conservative all-check aggregation.
  3. ``strong_feature``: Historical Phase 8 selective strong-feature aggregation.
  4. ``lateral_cylinder``: Historical Phase 9 lateral cylindrical silhouette reconstruction.
  5. ``spatial_orientation``: Lateral cylinder + orientation/corroboration + strict contradiction veto.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from engineering_graphics_ai.representation.models import (
    CorrespondenceReport,
    EpistemicStatus,
    FeatureCheckResult,
    LineSegment2D,
    ThreeDRepresentation,
    TwoDRepresentation,
    Verdict,
)

VariantName = Literal[
    "count_baseline",
    "conservative",
    "strong_feature",
    "lateral_cylinder",
    "spatial_orientation",
]


@dataclass
class CorrespondenceConfig:
    """Reference experimental tolerances (validated on dev data only)."""

    abs_tol_mm: float = 0.05
    rel_tol: float = 0.005  # 0.5%
    min_overlap_ratio: float = 0.50
    min_length_ratio: float = 0.60
    min_silhouette_ld_ratio: float = 0.10
    min_multi_cylinder_corroboration: float = 0.50
    parallel_angle_tol_deg: float = 2.0
    aspect_ratio_tol: float = 0.12
    dimension_match_tol_rel: float = 0.02
    enable_scale_estimation: bool = False
    scale_cluster_rel_tol: float = 0.01  # 1% relative consensus tolerance
    min_scale_consensus_features: int = 2
    variant: VariantName = "spatial_orientation"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "abs_tol_mm": self.abs_tol_mm,
            "rel_tol": self.rel_tol,
            "min_overlap_ratio": self.min_overlap_ratio,
            "min_length_ratio": self.min_length_ratio,
            "min_silhouette_ld_ratio": self.min_silhouette_ld_ratio,
            "min_multi_cylinder_corroboration": self.min_multi_cylinder_corroboration,
            "parallel_angle_tol_deg": self.parallel_angle_tol_deg,
            "aspect_ratio_tol": self.aspect_ratio_tol,
            "enable_scale_estimation": self.enable_scale_estimation,
        }


def _diameters_close(d1: float, d2: float, abs_tol: float, rel_tol: float) -> bool:
    tol = max(abs_tol, rel_tol * max(abs(d1), abs(d2), 1e-9))
    return abs(d1 - d2) <= tol


def _unit_dir(seg: LineSegment2D) -> tuple[float, float] | None:
    dx = seg.x2 - seg.x1
    dy = seg.y2 - seg.y1
    mag = math.hypot(dx, dy)
    if mag < 1e-9:
        return None
    return (dx / mag, dy / mag)


def _are_parallel(u: tuple[float, float], v: tuple[float, float], angle_tol_deg: float) -> bool:
    dot = abs(u[0] * v[0] + u[1] * v[1])
    cos_tol = math.cos(math.radians(angle_tol_deg))
    return dot >= cos_tol


def _is_axis_aligned_2d(u: tuple[float, float], angle_tol_deg: float = 5.0) -> bool:
    cos_tol = math.cos(math.radians(angle_tol_deg))
    return abs(u[0]) >= cos_tol or abs(u[1]) >= cos_tol


def _segment_pair_metrics(s1: LineSegment2D, s2: LineSegment2D) -> dict[str, float] | None:
    """Compute perpendicular separation, overlap ratio, and length ratio for parallel segments."""
    u1 = _unit_dir(s1)
    u2 = _unit_dir(s2)
    if u1 is None or u2 is None:
        return None

    # Project endpoints onto s1's axis (t) and normal (n)
    nx, ny = -u1[1], u1[0]
    p1_t0, p1_t1 = 0.0, s1.length
    q_a_t = (s2.x1 - s1.x1) * u1[0] + (s2.y1 - s1.y1) * u1[1]
    q_b_t = (s2.x2 - s1.x1) * u1[0] + (s2.y2 - s1.y1) * u1[1]
    p2_t0, p2_t1 = min(q_a_t, q_b_t), max(q_a_t, q_b_t)

    sep_a = abs((s2.x1 - s1.x1) * nx + (s2.y1 - s1.y1) * ny)
    sep_b = abs((s2.x2 - s1.x1) * nx + (s2.y2 - s1.y1) * ny)
    separation = 0.5 * (sep_a + sep_b)

    overlap = max(0.0, min(p1_t1, p2_t1) - max(p1_t0, p2_t0))
    min_len = min(s1.length, s2.length)
    max_len = max(s1.length, s2.length)
    if max_len < 1e-9 or min_len < 1e-9:
        return None

    return {
        "separation": separation,
        "overlap": overlap,
        "overlap_ratio": overlap / max_len,
        "length_ratio": min_len / max_len,
        "effective_length": overlap,
    }


def _estimate_scale(cad_2d: TwoDRepresentation, cad_3d: ThreeDRepresentation) -> tuple[float, str]:
    """Normalize coordinates into physical mm using declared units only (no dataset-specific hard-coding)."""
    scale_2d = cad_2d.unit_scale_to_mm
    scale_3d = cad_3d.unit_scale_to_mm
    if scale_2d is not None and scale_3d is not None and scale_3d > 0:
        return (scale_2d / scale_3d, "DECLARED_UNIT_RATIO")
    if scale_2d is not None:
        return (scale_2d, "DXF_DECLARED_UNITS")
    if scale_3d is not None:
        return (1.0, "STEP_DECLARED_UNITS_DXF_ASSUMED_MM")
    return (1.0, "UNIT_DEFAULT_UNDECLARED")


def _find_lateral_cylinder_matches(
    lines: list[LineSegment2D],
    target_diameter_mm: float,
    scale_to_mm: float,
    cfg: CorrespondenceConfig,
    require_axis_aligned: bool = True,
) -> list[dict[str, Any]]:
    """Identify parallel silhouette line pairs matching a cylindrical surface diameter."""
    if target_diameter_mm <= 0 or len(lines) < 2:
        return []

    # Filter out degenerate and centerline segments; keep bounded set for predictable latency
    usable: list[tuple[LineSegment2D, tuple[float, float]]] = []
    for seg in lines:
        if "CENTER" in seg.linetype.upper() or "CENTER" in seg.layer.upper():
            continue
        if seg.length * scale_to_mm < target_diameter_mm * cfg.min_silhouette_ld_ratio * 0.5:
            continue
        u = _unit_dir(seg)
        if u is None:
            continue
        if require_axis_aligned and not _is_axis_aligned_2d(u, angle_tol_deg=8.0):
            continue
        usable.append((seg, u))

    # Bound pairwise checks on dense slot drawings
    usable = sorted(usable, key=lambda x: x[0].length, reverse=True)[:180]
    matches: list[dict[str, Any]] = []

    for i in range(len(usable)):
        s1, u1 = usable[i]
        for j in range(i + 1, len(usable)):
            s2, u2 = usable[j]
            if not _are_parallel(u1, u2, cfg.parallel_angle_tol_deg):
                continue
            metrics = _segment_pair_metrics(s1, s2)
            if metrics is None:
                continue
            sep_mm = metrics["separation"] * scale_to_mm
            eff_len_mm = metrics["effective_length"] * scale_to_mm
            if not _diameters_close(sep_mm, target_diameter_mm, cfg.abs_tol_mm, cfg.rel_tol):
                continue
            if metrics["overlap_ratio"] < cfg.min_overlap_ratio:
                continue
            if metrics["length_ratio"] < cfg.min_length_ratio:
                continue
            ld_ratio = eff_len_mm / max(target_diameter_mm, 1e-9)
            if ld_ratio < cfg.min_silhouette_ld_ratio:
                continue

            matches.append(
                {
                    "diameter_3d_mm": round(target_diameter_mm, 4),
                    "separation_2d_mm": round(sep_mm, 4),
                    "overlap_ratio": round(metrics["overlap_ratio"], 4),
                    "length_ratio": round(metrics["length_ratio"], 4),
                    "silhouette_ld_ratio": round(ld_ratio, 4),
                    "layer_pair": [s1.layer, s2.layer],
                }
            )
            if len(matches) >= 5:
                return matches
    return matches


def _estimate_multi_feature_scale(
    cad_2d: TwoDRepresentation,
    cad_3d: ThreeDRepresentation,
    cfg: CorrespondenceConfig,
) -> tuple[float | None, str, dict[str, Any]]:
    """Estimate a general DXF->STEP uniform scale via multi-feature ratio consensus.

    Never hard-codes any dataset-specific scale factor. Uses only independent
    unique (2D diameter / 3D diameter) correspondences across circles->cylinders
    and arcs->circular edges. Returns (scale_3d_over_2d, source_label, diagnostics).
    """
    scale_2d_mm = cad_2d.unit_scale_to_mm if cad_2d.unit_scale_to_mm is not None else 1.0

    # Unique positive feature diameters
    c2_diams = sorted(set(round(c.diameter * scale_2d_mm, 5) for c in cad_2d.circles if c.diameter > 1e-6))
    a2_diams = sorted(set(round(a.radius * 2.0 * scale_2d_mm, 5) for a in cad_2d.arcs if a.radius > 1e-6))
    c3_diams = sorted(set(round(c.diameter, 5) for c in cad_3d.cylinders if c.diameter > 1e-6))
    e3_diams = sorted(set(round(e.radius * 2.0, 5) for e in cad_3d.circular_edges if e.radius > 1e-6))

    # 1. Check direct 1:1 metric agreement first (never override valid 1:1 geometry!)
    direct_hits = 0
    for d2 in c2_diams:
        if any(_diameters_close(d2, d3, cfg.abs_tol_mm, cfg.rel_tol) for d3 in c3_diams):
            direct_hits += 1
    for d2 in a2_diams:
        if any(_diameters_close(d2, d3, cfg.abs_tol_mm, cfg.rel_tol) for d3 in e3_diams):
            direct_hits += 1
    if direct_hits >= 1:
        return (1.0, "DIRECT_METRIC_1_TO_1", {"direct_hits": direct_hits})

    # 2. Build candidate ratios (d3 / d2) from independent typed feature pairs
    #    Each entry stores (ratio, feature_key_2d, feature_key_3d)
    candidates: list[tuple[float, str, str]] = []
    for d2 in c2_diams:
        for d3 in c3_diams:
            r = d3 / d2
            if 1e-4 <= r <= 1e4:
                candidates.append((r, f"circ:{d2}", f"cyl:{d3}"))
    for d2 in a2_diams:
        for d3 in e3_diams:
            r = d3 / d2
            if 1e-4 <= r <= 1e4:
                candidates.append((r, f"arc:{d2}", f"edge:{d3}"))

    if not candidates:
        return (None, "SCALE_UNESTIMABLE_NO_FEATURE_PAIRS", {"candidate_count": 0})

    # 3. Robust 1D ratio consensus clustering (relative tolerance cfg.scale_cluster_rel_tol)
    candidates.sort(key=lambda x: x[0])
    best_support = 0
    second_support = 0
    best_ratios: list[float] = []

    for i, (r_center, _, _) in enumerate(candidates):
        used_2d: set[str] = set()
        used_3d: set[str] = set()
        cluster_ratios: list[float] = []
        # Expand around anchor ratio
        for r_val, k2, k3 in candidates:
            if abs(r_val - r_center) / max(r_center, 1e-12) <= cfg.scale_cluster_rel_tol:
                if k2 not in used_2d and k3 not in used_3d:
                    used_2d.add(k2)
                    used_3d.add(k3)
                    cluster_ratios.append(r_val)
        sup = len(cluster_ratios)
        if sup > best_support:
            # Record previous best if it represents a meaningfully distinct scale
            if best_ratios:
                prev_med = sorted(best_ratios)[len(best_ratios) // 2]
                if abs(prev_med - r_center) / max(r_center, 1e-12) > 0.05:
                    second_support = best_support
            best_support = sup
            best_ratios = cluster_ratios
        elif sup > second_support and best_ratios:
            best_med = sorted(best_ratios)[len(best_ratios) // 2]
            if abs(best_med - r_center) / max(r_center, 1e-12) > 0.05:
                second_support = sup

    if best_support < cfg.min_scale_consensus_features:
        return (
            None,
            "SCALE_INSUFFICIENT_CONSENSUS",
            {"best_support": best_support, "required": cfg.min_scale_consensus_features},
        )
    if second_support >= best_support:
        return (
            None,
            "SCALE_AMBIGUOUS_TIE",
            {"best_support": best_support, "second_support": second_support},
        )

    best_ratios.sort()
    median_scale = best_ratios[len(best_ratios) // 2]
    return (
        median_scale,
        "MULTI_FEATURE_RATIO_CONSENSUS",
        {"best_support": best_support, "second_support": second_support, "estimated_scale_3d_per_2d": round(median_scale, 6)},
    )


def compare_2d_and_3d(
    cad_2d: TwoDRepresentation,
    cad_3d: ThreeDRepresentation,
    config: CorrespondenceConfig | None = None,
) -> CorrespondenceReport:
    """Compare a 2D DXF representation against a 3D STEP/STL representation."""
    cfg = config or CorrespondenceConfig()
    scale, scale_source = _estimate_scale(cad_2d, cad_3d)
    # Use 2D->mm conversion for physical comparisons against STEP diameters already normalized to mm
    scale_2d_mm = cad_2d.unit_scale_to_mm if cad_2d.unit_scale_to_mm is not None else 1.0

    # Optional general multi-feature scale consensus (never hard-codes any dataset scale!)
    if cfg.enable_scale_estimation and cfg.variant != "count_baseline":
        est_scale, est_source, est_diag = _estimate_multi_feature_scale(cad_2d, cad_3d, cfg)
        if est_scale is None:
            # Missing/ambiguous unannotated scale -> UNDETERMINED rather than false MISMATCH
            if not cad_2d.dimensions_mm:
                return CorrespondenceReport(
                    variant=cfg.variant,
                    overall_verdict=Verdict.UNDETERMINED,
                    decisive=False,
                    checks=[
                        FeatureCheckResult(
                            check_id="CM-SCL-001",
                            name="Multi-feature drawing scale estimation",
                            verdict=Verdict.UNDETERMINED,
                            confidence=0.0,
                            is_strong_check=False,
                            summary=f"Could not establish unambiguous drawing scale ({est_source}); abstaining.",
                            evidence=est_diag,
                        )
                    ],
                    abstention_reason=f"Ambiguous or missing scale metadata ({est_source}).",
                    parameters=cfg.to_dict(),
                    scale_used=None,
                    scale_source=est_source,
                )
        else:
            scale_2d_mm = scale_2d_mm * est_scale
            scale = est_scale
            scale_source = est_source

    checks: list[FeatureCheckResult] = []
    lateral_matches_all: list[dict[str, Any]] = []
    contradictions: list[str] = []

    if cfg.variant == "count_baseline":
        return _run_count_baseline(cad_2d, cad_3d, cfg, scale, scale_source)

    # ------------------------------------------------------------------
    # Check 1: 2D Circles (+ optional Lateral Silhouettes) vs 3D Cylinders
    # ------------------------------------------------------------------
    cyl_diams = sorted(round(c.diameter, 4) for c in cad_3d.cylinders if c.diameter > 0)
    unique_cyl_diams = sorted(set(round(d, 2) for d in cyl_diams))
    circ_diams = sorted(round(c.diameter * scale_2d_mm, 4) for c in cad_2d.circles if c.diameter > 0)

    enable_lateral = cfg.variant in ("lateral_cylinder", "spatial_orientation")
    if not unique_cyl_diams:
        # Check for spurious circles in 2D when 3D has zero cylindrical surfaces
        if circ_diams and cad_3d.format == "STEP":
            checks.append(
                FeatureCheckResult(
                    check_id="CM-CYL-001",
                    name="Circles/silhouettes vs 3D cylindrical surfaces",
                    verdict=Verdict.MISMATCH,
                    confidence=0.85,
                    is_strong_check=True,
                    is_contradiction=True,
                    summary=f"2D contains {len(circ_diams)} circle(s) but STEP reports 0 CYLINDRICAL_SURFACE entities.",
                    evidence={"circles_2d_mm": circ_diams[:10], "cylinders_3d_mm": []},
                )
            )
            contradictions.append("2D circles present with zero 3D cylindrical surfaces.")
        else:
            checks.append(
                FeatureCheckResult(
                    check_id="CM-CYL-001",
                    name="Circles/silhouettes vs 3D cylindrical surfaces",
                    verdict=Verdict.UNDETERMINED,
                    confidence=0.0,
                    is_strong_check=True,
                    summary="No cylindrical surfaces extracted from 3D model.",
                )
            )
    else:
        matched_via_circle: list[float] = []
        matched_via_lateral: list[float] = []
        unmatched_diams: list[float] = []

        for d3 in unique_cyl_diams:
            if any(_diameters_close(d2, d3, cfg.abs_tol_mm, cfg.rel_tol) for d2 in circ_diams):
                matched_via_circle.append(d3)
                continue
            if enable_lateral:
                lat = _find_lateral_cylinder_matches(
                    cad_2d.lines,
                    d3,
                    scale_2d_mm,
                    cfg,
                    require_axis_aligned=(cfg.variant == "spatial_orientation"),
                )
                if lat:
                    # Reject incidental matches in extremely dense parallel-line patterns if uncorroborated
                    if cfg.variant == "spatial_orientation" and len(cad_2d.lines) > 250 and len(lat) >= 5 and not circ_diams:
                        unmatched_diams.append(d3)
                    else:
                        matched_via_lateral.append(d3)
                        lateral_matches_all.extend(lat)
                    continue
            unmatched_diams.append(d3)

        matched_count = len(matched_via_circle) + len(matched_via_lateral)
        ratio = matched_count / len(unique_cyl_diams)

        if matched_count == len(unique_cyl_diams):
            verdict = Verdict.MATCH
            conf = 0.92 if not matched_via_lateral else 0.86
            summary = (
                f"All {matched_count}/{len(unique_cyl_diams)} unique 3D cylinder diameters corroborated "
                f"({len(matched_via_circle)} via circles, {len(matched_via_lateral)} via lateral silhouettes)."
            )
        elif matched_count > 0 and ratio >= cfg.min_multi_cylinder_corroboration and cfg.variant != "conservative":
            # Partial corroboration: if some diameters match but others are explicitly missing
            # Check if 2D has a conflicting circle diameter not present in 3D
            extra_circles = [
                d2 for d2 in set(round(x, 2) for x in circ_diams)
                if not any(_diameters_close(d2, d3, cfg.abs_tol_mm, cfg.rel_tol) for d3 in unique_cyl_diams)
            ]
            if extra_circles and not enable_lateral:
                verdict = Verdict.MISMATCH
                conf = 0.80
                contradictions.append(f"Unmatched 2D circle diameter(s): {extra_circles[:5]}")
                summary = f"Partial cylinder match ({matched_count}/{len(unique_cyl_diams)}) with conflicting 2D circles {extra_circles[:5]}."
            elif ratio >= 0.75:
                verdict = Verdict.MATCH
                conf = 0.72
                summary = f"Strong partial cylinder corroboration ({matched_count}/{len(unique_cyl_diams)} diameters matched)."
            else:
                verdict = Verdict.UNDETERMINED
                conf = 0.45
                summary = f"Incomplete cylinder corroboration ({matched_count}/{len(unique_cyl_diams)} diameters matched)."
        elif matched_count == 0 and (circ_diams or (enable_lateral and cad_2d.lines)):
            verdict = Verdict.MISMATCH
            conf = 0.88
            contradictions.append(
                f"0/{len(unique_cyl_diams)} unique 3D cylinder diameters matched in 2D."
            )
            summary = (
                f"None of the {len(unique_cyl_diams)} unique 3D cylinder diameters ({unique_cyl_diams[:5]}) "
                "matched 2D circles or silhouettes."
            )
        else:
            verdict = Verdict.UNDETERMINED
            conf = 0.35
            summary = f"Insufficient corroboration: {matched_count}/{len(unique_cyl_diams)} cylinder diameters matched."

        checks.append(
            FeatureCheckResult(
                check_id="CM-CYL-001",
                name="Circles/silhouettes vs 3D cylindrical surfaces",
                verdict=verdict,
                confidence=conf,
                is_strong_check=True,
                is_contradiction=(verdict == Verdict.MISMATCH),
                summary=summary,
                evidence={
                    "unique_cyl_diameters_mm": unique_cyl_diams,
                    "matched_via_circle_mm": matched_via_circle,
                    "matched_via_lateral_mm": matched_via_lateral,
                    "unmatched_mm": unmatched_diams,
                    "circle_count_2d": len(circ_diams),
                    "corroboration_ratio": round(ratio, 4),
                },
            )
        )

    # ------------------------------------------------------------------
    # Check 2: 2D Arcs vs 3D Circular Edges
    # ------------------------------------------------------------------
    edge_radii = sorted(set(round(e.radius, 2) for e in cad_3d.circular_edges if e.radius > 0))
    arc_radii = sorted(set(round(a.radius * scale_2d_mm, 2) for a in cad_2d.arcs if a.radius > 0))
    if not arc_radii or not edge_radii:
        checks.append(
            FeatureCheckResult(
                check_id="CM-ARC-001",
                name="2D arcs vs 3D circular edges",
                verdict=Verdict.UNDETERMINED,
                confidence=0.0,
                is_strong_check=False,
                summary="Arcs or 3D circular edges absent; check not decisive.",
            )
        )
    else:
        matched_arcs = [
            ar for ar in arc_radii
            if any(_diameters_close(ar * 2, er * 2, cfg.abs_tol_mm, cfg.rel_tol) for er in edge_radii)
        ]
        arc_ratio = len(matched_arcs) / len(arc_radii)
        if arc_ratio >= 0.8:
            av = Verdict.MATCH
        elif arc_ratio == 0.0:
            av = Verdict.MISMATCH
            contradictions.append("0% of 2D arc radii matched any 3D circular edge radius.")
        else:
            av = Verdict.UNDETERMINED
        checks.append(
            FeatureCheckResult(
                check_id="CM-ARC-001",
                name="2D arcs vs 3D circular edges",
                verdict=av,
                confidence=round(arc_ratio, 3),
                is_strong_check=True if av == Verdict.MATCH and len(arc_radii) >= 1 else False,
                is_contradiction=(av == Verdict.MISMATCH),
                summary=f"{len(matched_arcs)}/{len(arc_radii)} unique 2D arc radii match 3D circular edges.",
                evidence={"arc_radii_2d_mm": arc_radii[:10], "edge_radii_3d_mm": edge_radii[:10]},
            )
        )

    # ------------------------------------------------------------------
    # Check 3: Linear Profiles vs 3D Planar Faces
    # ------------------------------------------------------------------
    planar_count = len(cad_3d.planar_faces)
    line_count = len(cad_2d.lines)
    if planar_count > 0 and line_count >= 3:
        checks.append(
            FeatureCheckResult(
                check_id="CM-PLN-001",
                name="Linear profiles vs 3D planar faces",
                verdict=Verdict.MATCH,
                confidence=0.60,
                is_strong_check=False,
                summary=f"Both linear 2D profiles ({line_count} segments) and 3D planar faces ({planar_count}) are present.",
                evidence={"line_segments_2d": line_count, "planar_faces_3d": planar_count},
            )
        )
    elif planar_count > 0 and line_count == 0:
        checks.append(
            FeatureCheckResult(
                check_id="CM-PLN-001",
                name="Linear profiles vs 3D planar faces",
                verdict=Verdict.MISMATCH,
                confidence=0.70,
                is_strong_check=True,
                is_contradiction=True,
                summary="3D model has planar faces but 2D DXF contains zero linear segments.",
            )
        )
        contradictions.append("Zero 2D linear segments for planar 3D model.")
    else:
        checks.append(
            FeatureCheckResult(
                check_id="CM-PLN-001",
                name="Linear profiles vs 3D planar faces",
                verdict=Verdict.UNDETERMINED,
                confidence=0.0,
                is_strong_check=False,
                summary="Insufficient planar/linear evidence.",
            )
        )

    # ------------------------------------------------------------------
    # Check 4: Annotated Dimensions vs 3D Measurements
    # ------------------------------------------------------------------
    dims_2d = cad_2d.dimensions_mm
    ref_3d_vals: list[float] = []
    if cad_3d.bbox is not None:
        ref_3d_vals.extend(cad_3d.bbox.sorted_extents())
    ref_3d_vals.extend(unique_cyl_diams)
    ref_3d_vals.extend([r * 2.0 for r in edge_radii])
    ref_3d_vals = [v for v in ref_3d_vals if v > 0]

    if not dims_2d or not ref_3d_vals:
        checks.append(
            FeatureCheckResult(
                check_id="CM-DIM-001",
                name="Annotated dimensions vs 3D measurements",
                verdict=Verdict.UNDETERMINED,
                confidence=0.0,
                is_strong_check=False,
                summary="Missing explicit 2D text/CAD dimensions or 3D reference measurements (non-decisive).",
            )
        )
    else:
        matched_dims = [
            d for d in dims_2d
            if any(_diameters_close(d, r, cfg.abs_tol_mm, cfg.dimension_match_tol_rel) for r in ref_3d_vals)
        ]
        dim_ratio = len(matched_dims) / len(dims_2d)
        if dim_ratio >= 0.75:
            dv = Verdict.MATCH
        elif dim_ratio == 0.0:
            dv = Verdict.MISMATCH
            contradictions.append("No annotated 2D dimensions matched any 3D extent/diameter.")
        else:
            dv = Verdict.UNDETERMINED
        checks.append(
            FeatureCheckResult(
                check_id="CM-DIM-001",
                name="Annotated dimensions vs 3D measurements",
                verdict=dv,
                confidence=round(dim_ratio, 3),
                is_strong_check=True if dv in (Verdict.MATCH, Verdict.MISMATCH) else False,
                is_contradiction=(dv == Verdict.MISMATCH),
                summary=f"{len(matched_dims)}/{len(dims_2d)} annotated 2D dimensions match 3D extents or diameters.",
                evidence={"dimensions_2d_mm": dims_2d[:10], "matched_dimensions_mm": matched_dims[:10]},
            )
        )

    # ------------------------------------------------------------------
    # Check 5: Drawing View Extents vs Projected 3D Extents (weak check!)
    # ------------------------------------------------------------------
    if cad_2d.bbox is not None and cad_3d.bbox is not None and cad_2d.bbox.width > 0 and cad_2d.bbox.height > 0:
        w2, h2 = cad_2d.bbox.width * scale_2d_mm, cad_2d.bbox.height * scale_2d_mm
        ar2 = max(w2, h2) / max(min(w2, h2), 1e-9)
        ex = cad_3d.bbox.sorted_extents()
        pairs_3d = [(ex[2], ex[1]), (ex[2], ex[0]), (ex[1], ex[0])]
        best_err = min(
            abs(ar2 - (a / max(b, 1e-9))) / max(ar2, 1e-9)
            for a, b in pairs_3d
            if b > 1e-9
        ) if any(b > 1e-9 for _, b in pairs_3d) else 1.0
        # Treat sheet-level aspect ratio strictly as weak/non-decisive
        ev_verdict = Verdict.MATCH if best_err <= cfg.aspect_ratio_tol else Verdict.UNDETERMINED
        checks.append(
            FeatureCheckResult(
                check_id="CM-EXT-001",
                name="View/sheet extent aspect ratio vs 3D envelope",
                verdict=ev_verdict,
                confidence=round(max(0.0, 1.0 - best_err), 3),
                is_strong_check=False,  # Weak check: never overrides geometric contradictions
                summary=(
                    f"Best 2D-vs-3D aspect-ratio relative error = {best_err:.1%} "
                    "(weak sheet-level check; non-decisive)."
                ),
                evidence={
                    "bbox_2d_mm": [round(w2, 3), round(h2, 3)],
                    "bbox_3d_approx_mm": [round(v, 3) for v in ex],
                    "bbox_3d_method": cad_3d.bbox.method,
                    "best_aspect_ratio_error": round(best_err, 4),
                },
            )
        )
    else:
        checks.append(
            FeatureCheckResult(
                check_id="CM-EXT-001",
                name="View/sheet extent aspect ratio vs 3D envelope",
                verdict=Verdict.UNDETERMINED,
                confidence=0.0,
                is_strong_check=False,
                summary="2D or 3D bounding extent unavailable.",
            )
        )

    # ------------------------------------------------------------------
    # Check 6: Centerlines & Symmetry Evidence (weak supporting check)
    # ------------------------------------------------------------------
    if cad_2d.centerline_count > 0 and cad_3d.symmetry_hints:
        checks.append(
            FeatureCheckResult(
                check_id="CM-SYM-001",
                name="Centerlines and axial symmetry evidence",
                verdict=Verdict.MATCH,
                confidence=0.55,
                is_strong_check=False,
                summary="2D centerlines and 3D axial symmetry hints co-occur.",
            )
        )
    else:
        checks.append(
            FeatureCheckResult(
                check_id="CM-SYM-001",
                name="Centerlines and axial symmetry evidence",
                verdict=Verdict.UNDETERMINED,
                confidence=0.0,
                is_strong_check=False,
                summary="Insufficient centerline/symmetry evidence (non-decisive).",
            )
        )

    # ------------------------------------------------------------------
    # Variant-specific Verdict Aggregation
    # ------------------------------------------------------------------
    overall, abstention = _aggregate_verdict(checks, contradictions, cfg)
    return CorrespondenceReport(
        variant=cfg.variant,
        overall_verdict=overall,
        decisive=(overall != Verdict.UNDETERMINED),
        checks=checks,
        lateral_matches=lateral_matches_all,
        contradictions=contradictions,
        abstention_reason=abstention,
        parameters=cfg.to_dict(),
        scale_used=scale,
        scale_source=scale_source,
    )


def _run_count_baseline(
    cad_2d: TwoDRepresentation,
    cad_3d: ThreeDRepresentation,
    cfg: CorrespondenceConfig,
    scale: float,
    scale_source: str,
) -> CorrespondenceReport:
    """Naive primitive-count baseline (for scientific ablation comparison only)."""
    c2 = len(cad_2d.circles)
    c3 = len(cad_3d.cylinders)
    verdict = Verdict.MATCH if (c2 == c3 and c2 > 0) else (Verdict.MISMATCH if c2 != c3 and (c2 > 0 or c3 > 0) else Verdict.UNDETERMINED)
    return CorrespondenceReport(
        variant="count_baseline",
        overall_verdict=verdict,
        decisive=(verdict != Verdict.UNDETERMINED),
        checks=[
            FeatureCheckResult(
                check_id="CM-CNT-001",
                name="Naive circle-vs-cylinder count",
                verdict=verdict,
                confidence=0.5,
                is_strong_check=True,
                is_contradiction=(verdict == Verdict.MISMATCH),
                summary=f"2D circles={c2}, 3D cylinders={c3}.",
            )
        ],
        contradictions=[] if verdict != Verdict.MISMATCH else [f"Count mismatch: {c2} vs {c3}"],
        abstention_reason="No circles or cylinders." if verdict == Verdict.UNDETERMINED else None,
        parameters=cfg.to_dict(),
        scale_used=scale,
        scale_source=scale_source,
    )


def _aggregate_verdict(
    checks: list[FeatureCheckResult],
    contradictions: list[str],
    cfg: CorrespondenceConfig,
) -> tuple[Verdict, str | None]:
    """Apply variant-specific evidence aggregation with strict contradiction veto."""
    # Strict contradiction veto across all non-baseline variants
    if any(c.is_contradiction for c in checks):
        return (Verdict.MISMATCH, None)

    if cfg.variant == "conservative":
        # Phase 7 behavior: requires EVERY check to be decisive MATCH; any UNDETERMINED abstains
        if all(c.verdict == Verdict.MATCH for c in checks):
            return (Verdict.MATCH, None)
        return (
            Verdict.UNDETERMINED,
            "Conservative aggregation abstained because one or more checks were undetermined.",
        )

    # Phases 8, 9, and spatial_orientation:
    # Selective aggregation over strong geometric checks; weak checks (dims/aspect/symmetry) are non-decisive.
    strong = [c for c in checks if c.is_strong_check]
    strong_matches = [c for c in strong if c.verdict == Verdict.MATCH]
    if strong_matches and not contradictions:
        return (Verdict.MATCH, None)

    return (
        Verdict.UNDETERMINED,
        "No strong geometric check achieved decisive MATCH without contradiction.",
    )
