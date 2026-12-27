"""2D DXF CAD analyzer using ezdxf with exact extraction vs inferred feature separation."""

from __future__ import annotations

import io
import math
import re
from collections import Counter, defaultdict
from typing import Any

from engineering_graphics_ai.representation.models import (
    ArcFeature2D,
    BoundingBox2D,
    CircleFeature2D,
    DrawingView2D,
    EpistemicStatus,
    LineSegment2D,
    TwoDRepresentation,
)

# AutoCAD INSUNITS -> (label, scale_factor_to_mm)
_INSUNITS_MAP: dict[int, tuple[str, float | None]] = {
    0: ("UNITLESS", None),
    1: ("INCHES", 25.4),
    2: ("FEET", 304.8),
    3: ("MILES", 1_609_344.0),
    4: ("MILLIMETERS", 1.0),
    5: ("CENTIMETERS", 10.0),
    6: ("METERS", 1000.0),
    7: ("KILOMETERS", 1_000_000.0),
    8: ("MICROINCHES", 0.0000254),
    9: ("MILS", 0.0254),
    10: ("YARDS", 914.4),
    14: ("DECIMETERS", 100.0),
}

_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_VIEW_LABEL_RE = re.compile(
    r"\b(FRONT VIEW|TOP VIEW|SIDE VIEW|LEFT VIEW|RIGHT VIEW|ELEVATION|PLAN|SECTION|ISOMETRIC|DETAIL)\b",
    re.IGNORECASE,
)


def _is_center_linetype(layer: str, linetype: str) -> bool:
    u = f"{layer} {linetype}".upper()
    return "CENTER" in u or "CENTRE" in u or "CL" in layer.upper().split("_")


def _is_hidden_linetype(layer: str, linetype: str) -> bool:
    u = f"{layer} {linetype}".upper()
    return "HIDDEN" in u or "DASH" in u


def analyze_dxf_bytes(data: bytes, filename: str = "drawing.dxf") -> TwoDRepresentation:
    """Parse DXF bytes with ezdxf into a normalized TwoDRepresentation."""
    import ezdxf

    warnings: list[str] = []
    # Normalize CRLF/CR to LF: ezdxf.read(StringIO) can silently drop entities on CRLF streams.
    decoded = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    text_stream = io.StringIO(decoded)
    try:
        doc = ezdxf.read(text_stream)
    except Exception as exc:
        return TwoDRepresentation(
            filename=filename,
            parser_status="PARSE_ERROR",
            warnings=[f"Failed to parse DXF: {exc}"],
        )

    raw_insunits = doc.header.get("$INSUNITS", 0)
    insunits = int(raw_insunits) if raw_insunits is not None else 0
    unit_label, unit_scale = _INSUNITS_MAP.get(insunits, (f"INSUNITS_{insunits}", None))
    if unit_scale is None:
        warnings.append("DXF $INSUNITS is unset/unitless; geometric comparisons assume mm only when corroborated.")

    layers = sorted(layer.dxf.name for layer in doc.layers)
    linetypes = sorted(lt.dxf.name for lt in doc.linetypes)
    block_names = sorted(b.name for b in doc.blocks if not b.name.startswith("*"))

    entity_counts: Counter[str] = Counter()
    lines: list[LineSegment2D] = []
    circles: list[CircleFeature2D] = []
    arcs: list[ArcFeature2D] = []
    dimensions_mm: list[float] = []
    raw_dimensions: list[dict[str, Any]] = []
    texts: list[str] = []
    insert_count = 0
    closed_profile_count = 0
    centerline_count = 0
    hidden_line_count = 0

    points_for_bbox: list[tuple[float, float]] = []

    msp = doc.modelspace()
    for entity in msp:
        etype = entity.dxftype()
        entity_counts[etype] += 1
        layer = str(getattr(entity.dxf, "layer", "0"))
        linetype = str(getattr(entity.dxf, "linetype", "BYLAYER"))

        is_center = _is_center_linetype(layer, linetype)
        is_hidden = _is_hidden_linetype(layer, linetype)

        try:
            if etype == "LINE":
                s = entity.dxf.start
                e = entity.dxf.end
                seg = LineSegment2D(
                    x1=float(s.x),
                    y1=float(s.y),
                    x2=float(e.x),
                    y2=float(e.y),
                    layer=layer,
                    linetype=linetype,
                )
                lines.append(seg)
                points_for_bbox.extend([(seg.x1, seg.y1), (seg.x2, seg.y2)])
                if is_center:
                    centerline_count += 1
                if is_hidden:
                    hidden_line_count += 1

            elif etype == "CIRCLE":
                c = entity.dxf.center
                r = float(entity.dxf.radius)
                if r > 0:
                    circles.append(
                        CircleFeature2D(
                            cx=float(c.x),
                            cy=float(c.y),
                            radius=r,
                            layer=layer,
                            linetype=linetype,
                            status=EpistemicStatus.OBSERVED,
                        )
                    )
                    points_for_bbox.extend([(c.x - r, c.y - r), (c.x + r, c.y + r)])
                    closed_profile_count += 1

            elif etype == "ARC":
                c = entity.dxf.center
                r = float(entity.dxf.radius)
                sa = float(entity.dxf.start_angle)
                ea = float(entity.dxf.end_angle)
                if r > 0:
                    arcs.append(
                        ArcFeature2D(
                            cx=float(c.x),
                            cy=float(c.y),
                            radius=r,
                            start_angle_deg=sa,
                            end_angle_deg=ea,
                            layer=layer,
                            status=EpistemicStatus.OBSERVED,
                        )
                    )
                    points_for_bbox.extend([(c.x - r, c.y - r), (c.x + r, c.y + r)])

            elif etype == "LWPOLYLINE":
                pts = list(entity.get_points("xy"))
                if pts:
                    for px, py in pts:
                        points_for_bbox.append((float(px), float(py)))
                    is_closed = bool(entity.closed)
                    if is_closed:
                        closed_profile_count += 1
                    seg_count = len(pts) if is_closed else max(0, len(pts) - 1)
                    for i in range(seg_count):
                        p1 = pts[i]
                        p2 = pts[(i + 1) % len(pts)]
                        lines.append(
                            LineSegment2D(
                                x1=float(p1[0]),
                                y1=float(p1[1]),
                                x2=float(p2[0]),
                                y2=float(p2[1]),
                                layer=layer,
                                linetype=linetype,
                            )
                        )
                    if is_center:
                        centerline_count += seg_count
                    if is_hidden:
                        hidden_line_count += seg_count

            elif etype == "POLYLINE":
                pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
                if pts:
                    points_for_bbox.extend(pts)
                    is_closed = bool(entity.is_closed)
                    if is_closed:
                        closed_profile_count += 1
                    seg_count = len(pts) if is_closed else max(0, len(pts) - 1)
                    for i in range(seg_count):
                        p1 = pts[i]
                        p2 = pts[(i + 1) % len(pts)]
                        lines.append(
                            LineSegment2D(
                                x1=p1[0],
                                y1=p1[1],
                                x2=p2[0],
                                y2=p2[1],
                                layer=layer,
                                linetype=linetype,
                            )
                        )

            elif etype == "ELLIPSE":
                c = entity.dxf.center
                maj = entity.dxf.major_axis
                rad = math.hypot(float(maj.x), float(maj.y))
                points_for_bbox.extend([(c.x - rad, c.y - rad), (c.x + rad, c.y + rad)])

            elif etype == "SPLINE":
                ctrl = list(entity.control_points)
                for p in ctrl:
                    points_for_bbox.append((float(p[0]), float(p[1])))

            elif etype == "TEXT":
                txt = str(entity.dxf.text).strip()
                if txt:
                    texts.append(txt)

            elif etype == "MTEXT":
                txt = str(entity.plain_text()).strip()
                if txt:
                    texts.append(txt)

            elif etype == "DIMENSION":
                val = getattr(entity.dxf, "actual_measurement", None)
                text_override = str(getattr(entity.dxf, "text", "") or "").strip()
                dim_info: dict[str, Any] = {
                    "layer": layer,
                    "dimtype": int(getattr(entity.dxf, "dimtype", 0) or 0),
                    "text_override": text_override,
                    "actual_measurement": float(val) if val is not None else None,
                }
                raw_dimensions.append(dim_info)
                numeric: float | None = None
                if val is not None and float(val) > 0:
                    numeric = float(val)
                elif text_override and text_override != "<>":
                    m = _NUMBER_RE.search(text_override)
                    if m:
                        numeric = float(m.group(0))
                if numeric is not None and numeric > 0:
                    scale = unit_scale if unit_scale is not None else 1.0
                    dimensions_mm.append(round(numeric * scale, 6))

            elif etype == "INSERT":
                insert_count += 1
                ins = entity.dxf.insert
                points_for_bbox.append((float(ins.x), float(ins.y)))

        except Exception as exc:
            warnings.append(f"Skipped malformed {etype} entity on layer '{layer}': {exc}")

    bbox: BoundingBox2D | None = None
    if points_for_bbox:
        xs = [p[0] for p in points_for_bbox]
        ys = [p[1] for p in points_for_bbox]
        bbox = BoundingBox2D(min_x=min(xs), min_y=min(ys), max_x=max(xs), max_y=max(ys))

    concentric_groups = _detect_concentric_circles(circles)
    inferred_features = _infer_2d_features(circles, arcs, lines, concentric_groups)
    probable_views = _cluster_probable_views(lines, circles, arcs, texts)
    title_block = _detect_title_block(texts, block_names)

    return TwoDRepresentation(
        filename=filename,
        format="DXF",
        units=unit_label,
        unit_scale_to_mm=unit_scale,
        dxf_version=str(doc.dxfversion),
        entity_counts=dict(entity_counts),
        layers=layers,
        linetypes=linetypes,
        block_names=block_names,
        insert_count=insert_count,
        dimensions_mm=sorted(set(dimensions_mm)),
        raw_dimensions=raw_dimensions,
        texts=texts,
        lines=lines,
        circles=circles,
        arcs=arcs,
        closed_profile_count=closed_profile_count,
        concentric_groups=concentric_groups,
        probable_views=probable_views,
        inferred_features=inferred_features,
        title_block_detected=title_block,
        centerline_count=centerline_count,
        hidden_line_count=hidden_line_count,
        bbox=bbox,
        parser_status="PARSED",
        warnings=warnings,
    )


def _detect_concentric_circles(
    circles: list[CircleFeature2D], center_tol: float = 1e-2
) -> list[dict[str, Any]]:
    """Group circles sharing nearly identical centers."""
    groups: list[list[CircleFeature2D]] = []
    for c in circles:
        placed = False
        for g in groups:
            ref = g[0]
            if math.hypot(c.cx - ref.cx, c.cy - ref.cy) <= center_tol:
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])

    out: list[dict[str, Any]] = []
    for g in groups:
        if len(g) >= 2:
            out.append(
                {
                    "center": [round(g[0].cx, 4), round(g[0].cy, 4)],
                    "radii": sorted(round(c.radius, 4) for c in g),
                    "count": len(g),
                    "status": EpistemicStatus.INFERRED.value,
                }
            )
    return out


def _infer_2d_features(
    circles: list[CircleFeature2D],
    arcs: list[ArcFeature2D],
    lines: list[LineSegment2D],
    concentric_groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Infer candidate holes, fillets, slots without claiming certainty."""
    features: list[dict[str, Any]] = []
    for g in concentric_groups:
        features.append(
            {
                "type": "possible_counterbore_or_coaxial_feature",
                "evidence": g,
                "status": EpistemicStatus.INFERRED.value,
            }
        )
    # Candidate fillets: quarter-circle arcs (sweep ~ 90 deg)
    fillet_arcs = 0
    for a in arcs:
        sweep = (a.end_angle_deg - a.start_angle_deg) % 360.0
        if 75.0 <= sweep <= 105.0:
            fillet_arcs += 1
    if fillet_arcs:
        features.append(
            {
                "type": "possible_fillet_arcs",
                "count": fillet_arcs,
                "status": EpistemicStatus.INFERRED.value,
            }
        )
    # Candidate slots: opposing semicircular arcs with equal radius
    semi_arcs = [a for a in arcs if 165.0 <= ((a.end_angle_deg - a.start_angle_deg) % 360.0) <= 195.0]
    if len(semi_arcs) >= 2:
        by_r: dict[float, int] = defaultdict(int)
        for a in semi_arcs:
            by_r[round(a.radius, 2)] += 1
        slot_pairs = sum(v // 2 for v in by_r.values() if v >= 2)
        if slot_pairs:
            features.append(
                {
                    "type": "possible_obround_slots",
                    "count": slot_pairs,
                    "status": EpistemicStatus.INFERRED.value,
                }
            )
    if circles and not concentric_groups:
        features.append(
            {
                "type": "circular_features_candidate_holes_or_bosses",
                "count": len(circles),
                "status": EpistemicStatus.INFERRED.value,
            }
        )
    return features


def _cluster_probable_views(
    lines: list[LineSegment2D],
    circles: list[CircleFeature2D],
    arcs: list[ArcFeature2D],
    texts: list[str],
) -> list[DrawingView2D]:
    """Simple spatial clustering to identify probable separated orthographic views."""
    centers: list[tuple[float, float]] = []
    for l in lines:
        centers.append(((l.x1 + l.x2) / 2.0, (l.y1 + l.y2) / 2.0))
    for c in circles:
        centers.append((c.cx, c.cy))
    for a in arcs:
        centers.append((a.cx, a.cy))

    if not centers:
        return []

    xs = [p[0] for p in centers]
    ys = [p[1] for p in centers]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    gap_threshold = max(span * 0.18, 5.0)

    # Greedy single-link clustering bounded for speed on large DXFs
    sample_centers = centers[:400]
    clusters: list[list[tuple[float, float]]] = []
    for pt in sample_centers:
        matched_idx: int | None = None
        for idx, cl in enumerate(clusters):
            if any(math.hypot(pt[0] - q[0], pt[1] - q[1]) <= gap_threshold for q in cl[:20]):
                matched_idx = idx
                break
        if matched_idx is None:
            clusters.append([pt])
        else:
            clusters[matched_idx].append(pt)

    labels = [m.group(0).upper() for t in texts for m in _VIEW_LABEL_RE.finditer(t)]
    views: list[DrawingView2D] = []
    for i, cl in enumerate(clusters):
        if len(cl) < 2 and len(clusters) > 1:
            continue
        cxs = [p[0] for p in cl]
        cys = [p[1] for p in cl]
        label = labels[i] if i < len(labels) else None
        views.append(
            DrawingView2D(
                view_id=f"view_{i+1}",
                bbox=BoundingBox2D(min_x=min(cxs), min_y=min(cys), max_x=max(cxs), max_y=max(cys)),
                entity_count=len(cl),
                label=label,
                inferred_type=label or "PROBABLE_VIEW_CLUSTER",
                status=EpistemicStatus.INFERRED,
            )
        )
    return views


def _detect_title_block(texts: list[str], block_names: list[str]) -> bool:
    joined = " ".join(texts + block_names).upper()
    keywords = ("TITLE", "DRAWN BY", "SCALE", "DATE", "SHEET", "PROJECTION", "CHECKED")
    hits = sum(1 for k in keywords if k in joined)
    return hits >= 2
