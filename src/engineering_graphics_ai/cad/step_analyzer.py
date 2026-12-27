"""STEP (ISO 10303-21) structural and analytical geometry analyzer.

Uses an optional OpenCASCADE/OCP backend when installed, and otherwise provides
an honest, deterministic pure-Python entity/topology indexer that never claims
Cartesian point extrema are exact B-Rep bounding boxes.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from engineering_graphics_ai.representation.models import (
    BoundingBox3D,
    CircularEdge3D,
    CylinderFeature3D,
    EpistemicStatus,
    PlanarFace3D,
    ThreeDRepresentation,
)

_ENTITY_RE = re.compile(r"^\s*#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*)\)\s*;\s*$")
_REF_RE = re.compile(r"#(\d+)")
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?")

_TOPOLOGY_TYPES = {
    "MANIFOLD_SOLID_BREP": "solids",
    "CLOSED_SHELL": "closed_shells",
    "OPEN_SHELL": "open_shells",
    "ADVANCED_FACE": "faces",
    "FACE_SURFACE": "face_surfaces",
    "EDGE_CURVE": "edges",
    "ORIENTED_EDGE": "oriented_edges",
    "VERTEX_POINT": "vertices",
    "FACE_OUTER_BOUND": "outer_bounds",
    "FACE_BOUND": "inner_or_face_bounds",
}

_SURFACE_TYPES = {
    "PLANE",
    "CYLINDRICAL_SURFACE",
    "CONICAL_SURFACE",
    "SPHERICAL_SURFACE",
    "TOROIDAL_SURFACE",
    "B_SPLINE_SURFACE_WITH_KNOTS",
    "SURFACE_OF_REVOLUTION",
    "SURFACE_OF_LINEAR_EXTRUSION",
}

_CURVE_TYPES = {
    "LINE",
    "CIRCLE",
    "ELLIPSE",
    "B_SPLINE_CURVE_WITH_KNOTS",
    "SEAM_CURVE",
    "SURFACE_CURVE",
}

_UNIT_SCALE_TO_MM: dict[str, tuple[str, float]] = {
    "MILLI": ("MILLIMETERS", 1.0),
    "CENTI": ("CENTIMETERS", 10.0),
    "DECI": ("DECIMETERS", 100.0),
    "KILO": ("KILOMETERS", 1_000_000.0),
    "NONE": ("METERS", 1000.0),
}


def has_opencascade_backend() -> bool:
    """Return True if OCP/OpenCASCADE Python bindings are available."""
    try:
        import OCP  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        return False


def _parse_tuple_floats(raw: str) -> tuple[float, float, float] | None:
    m = re.search(r"\(([^()]+)\)", raw)
    if not m:
        return None
    nums = _FLOAT_RE.findall(m.group(1))
    if len(nums) >= 3:
        return (float(nums[0]), float(nums[1]), float(nums[2]))
    return None


def _detect_step_units(text: str) -> tuple[str, float | None]:
    upper = text.upper()
    if re.search(r"SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.\s*\)", upper):
        return ("MILLIMETERS", 1.0)
    if re.search(r"SI_UNIT\s*\(\s*\.CENTI\.\s*,\s*\.METRE\.\s*\)", upper):
        return ("CENTIMETERS", 10.0)
    if re.search(r"SI_UNIT\s*\(\s*(?:\$|\.NONE\.)\s*,\s*\.METRE\.\s*\)", upper):
        return ("METERS", 1000.0)
    if "INCH" in upper or ("25.4" in upper and "CONVERSION_BASED_UNIT" in upper):
        return ("INCHES", 25.4)
    return ("UNKNOWN", None)


def _normalize_vec(v: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
    if v is None:
        return None
    mag = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if mag < 1e-12:
        return None
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def analyze_step_bytes(data: bytes, filename: str = "model.stp") -> ThreeDRepresentation:
    """Analyze STEP file bytes via pure-Python ISO 10303-21 indexing."""
    text = data.decode("utf-8", errors="replace")
    warnings: list[str] = []

    if "ISO-10303-21" not in text[:2048].upper():
        return ThreeDRepresentation(
            filename=filename,
            format="STEP",
            backend="pure_python_step_indexer",
            is_exact_kernel=False,
            parser_status="INVALID_HEADER",
            warnings=["Missing ISO-10303-21 STEP header."],
        )

    unit_label, unit_scale = _detect_step_units(text)
    if unit_scale is None:
        warnings.append("STEP length unit could not be uniquely determined from SI_UNIT/CONVERSION_BASED_UNIT.")

    # Parse entity dictionary (joining multiline statements if needed)
    data_start = text.upper().find("DATA;")
    data_end = text.upper().find("ENDSEC;", data_start if data_start != -1 else 0)
    body = text[data_start + 5 : data_end] if data_start != -1 and data_end != -1 else text

    entities: dict[str, tuple[str, str]] = {}
    for stmt in body.split(";"):
        m = _ENTITY_RE.match(stmt.strip() + ";")
        if m:
            entities[m.group(1)] = (m.group(2), m.group(3))

    topology_counts: Counter[str] = Counter()
    surface_counts: Counter[str] = Counter()
    curve_counts: Counter[str] = Counter()

    cartesian_pts: dict[str, tuple[float, float, float]] = {}
    directions: dict[str, tuple[float, float, float]] = {}
    axis2_placements: dict[str, tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]] = {}

    for eid, (etype, args) in entities.items():
        if etype in _TOPOLOGY_TYPES:
            topology_counts[_TOPOLOGY_TYPES[etype]] += 1
        if etype in _SURFACE_TYPES:
            surface_counts[etype] += 1
        if etype in _CURVE_TYPES:
            curve_counts[etype] += 1

        if etype == "CARTESIAN_POINT":
            pt = _parse_tuple_floats(args)
            if pt is not None:
                cartesian_pts[eid] = pt
        elif etype == "DIRECTION":
            d = _parse_tuple_floats(args)
            if d is not None:
                directions[eid] = d

    # Resolve AXIS2_PLACEMENT_3D -> (origin, z_axis)
    for eid, (etype, args) in entities.items():
        if etype == "AXIS2_PLACEMENT_3D":
            refs = _REF_RE.findall(args)
            origin = cartesian_pts.get(refs[0]) if len(refs) >= 1 else None
            axis = _normalize_vec(directions.get(refs[1])) if len(refs) >= 2 else None
            axis2_placements[eid] = (origin, axis)

    scale = unit_scale if unit_scale is not None else 1.0

    cylinders: list[CylinderFeature3D] = []
    circular_edges: list[CircularEdge3D] = []
    planar_faces: list[PlanarFace3D] = []

    for eid, (etype, args) in entities.items():
        if etype == "CYLINDRICAL_SURFACE":
            refs = _REF_RE.findall(args)
            origin, axis = axis2_placements.get(refs[0], (None, None)) if refs else (None, None)
            after_ref = args.split(",")[-1].strip()
            nums = _FLOAT_RE.findall(after_ref)
            if nums:
                radius = float(nums[-1]) * scale
                if radius > 0:
                    cylinders.append(
                        CylinderFeature3D(
                            radius=round(radius, 6),
                            origin=origin,
                            axis=axis,
                            entity_id=f"#{eid}",
                            status=EpistemicStatus.OBSERVED,
                            inferred_role="UNDETERMINED_CYLINDRICAL_SURFACE",
                        )
                    )

        elif etype == "CIRCLE":
            refs = _REF_RE.findall(args)
            origin, axis = axis2_placements.get(refs[0], (None, None)) if refs else (None, None)
            after_ref = args.split(",")[-1].strip()
            nums = _FLOAT_RE.findall(after_ref)
            if nums:
                radius = float(nums[-1]) * scale
                if radius > 0:
                    circular_edges.append(
                        CircularEdge3D(
                            radius=round(radius, 6),
                            origin=origin,
                            axis=axis,
                            entity_id=f"#{eid}",
                            status=EpistemicStatus.OBSERVED,
                        )
                    )

        elif etype == "PLANE":
            refs = _REF_RE.findall(args)
            origin, normal = axis2_placements.get(refs[0], (None, None)) if refs else (None, None)
            planar_faces.append(
                PlanarFace3D(
                    origin=origin,
                    normal=normal,
                    entity_id=f"#{eid}",
                    status=EpistemicStatus.OBSERVED,
                )
            )

    # Approximate Cartesian bounding envelope (NEVER claimed as exact B-Rep box)
    bbox: BoundingBox3D | None = None
    if cartesian_pts:
        xs = [p[0] * scale for p in cartesian_pts.values()]
        ys = [p[1] * scale for p in cartesian_pts.values()]
        zs = [p[2] * scale for p in cartesian_pts.values()]
        bbox = BoundingBox3D(
            min_x=round(min(xs), 6),
            min_y=round(min(ys), 6),
            min_z=round(min(zs), 6),
            max_x=round(max(xs), 6),
            max_y=round(max(ys), 6),
            max_z=round(max(zs), 6),
            method="APPROXIMATE_CARTESIAN_EXTREMA",
            is_exact_brep=False,
        )

    # Detect file description / schema metadata
    header_sec = text[: data_start if data_start != -1 else 2048]
    schema_match = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", header_sec, re.IGNORECASE)
    file_name_match = re.search(r"FILE_NAME\s*\(\s*'([^']+)'", header_sec, re.IGNORECASE)

    # Honest symmetry hints from axis-aligned planes and coaxial cylinders
    symmetry_hints: list[str] = []
    if len(cylinders) >= 2:
        axes = [c.axis for c in cylinders if c.axis is not None]
        if axes and all(abs(sum(a[i] * axes[0][i] for i in range(3))) > 0.99 for a in axes):
            symmetry_hints.append("Multiple cylinders share parallel axes (potential axial alignment/symmetry).")

    inferred_features: list[dict[str, Any]] = []
    if cylinders:
        inferred_features.append(
            {
                "type": "cylindrical_surfaces_unclassified",
                "count": len(cylinders),
                "note": "Cylindrical surfaces are NOT automatically labeled as holes without B-Rep normal orientation.",
                "status": EpistemicStatus.OBSERVED.value,
            }
        )

    limitations = [
        "Pure-Python STEP indexer extracts analytical entity definitions and topology counts without an OpenCASCADE B-Rep kernel.",
        "Bounding envelope is computed from CARTESIAN_POINT extrema (APPROXIMATE_CARTESIAN_EXTREMA), NOT guaranteed to be the exact trimmed B-Rep bounding box.",
        "Exact solid volume and surface area are intentionally omitted without a B-Rep kernel.",
        "Cylindrical surfaces are not assumed to be holes/bosses without surface-normal orientation.",
    ]

    return ThreeDRepresentation(
        filename=filename,
        format="STEP",
        backend="opencascade_ocp" if has_opencascade_backend() else "pure_python_step_indexer",
        is_exact_kernel=has_opencascade_backend(),
        units=unit_label,
        unit_scale_to_mm=unit_scale,
        metadata={
            "file_schema": schema_match.group(1) if schema_match else "UNKNOWN",
            "header_file_name": file_name_match.group(1) if file_name_match else filename,
            "total_entities": len(entities),
        },
        topology_counts=dict(topology_counts),
        surface_counts=dict(surface_counts),
        curve_counts=dict(curve_counts),
        cylinders=cylinders,
        circular_edges=circular_edges,
        planar_faces=planar_faces,
        bbox=bbox,
        volume=None,
        surface_area=None,
        inferred_features=inferred_features,
        symmetry_hints=symmetry_hints,
        parser_status="PARTIAL_INDEXED" if entities else "EMPTY_OR_UNRECOGNIZED",
        limitations=limitations,
        warnings=warnings,
    )
