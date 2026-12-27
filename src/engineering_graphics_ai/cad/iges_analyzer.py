"""IGES structural header and entity counter with explicit limitations."""

from __future__ import annotations

from collections import Counter

from engineering_graphics_ai.representation.models import ThreeDRepresentation

_IGES_ENTITY_NAMES: dict[int, str] = {
    100: "CIRCULAR_ARC",
    102: "COMPOSITE_CURVE",
    108: "PLANE",
    110: "LINE",
    116: "POINT",
    120: "SURFACE_OF_REVOLUTION",
    122: "TABULATED_CYLINDER",
    124: "TRANSFORMATION_MATRIX",
    126: "RATIONAL_B_SPLINE_CURVE",
    128: "RATIONAL_B_SPLINE_SURFACE",
    142: "CURVE_ON_PARAMETRIC_SURFACE",
    144: "TRIMMED_PARAMETRIC_SURFACE",
    186: "MANIFOLD_SOLID_BREP",
    314: "COLOR_DEFINITION",
    406: "PROPERTY",
}


def analyze_iges_bytes(data: bytes, filename: str = "model.igs") -> ThreeDRepresentation:
    """Perform honest structural section/entity indexing on an ASCII IGES file."""
    text = data.decode("latin-1", errors="replace")
    lines = text.splitlines()
    sections = Counter()
    entity_counts: Counter[str] = Counter()

    for line in lines:
        if len(line) >= 73:
            sec = line[72]
            sections[sec] += 1
            if sec == "D" and line[8:16].strip().isdigit():
                code = int(line[:8].strip()) if line[:8].strip().isdigit() else -1
                if code in _IGES_ENTITY_NAMES:
                    entity_counts[_IGES_ENTITY_NAMES[code]] += 1

    # Each D entry spans 2 lines
    for k in list(entity_counts.keys()):
        entity_counts[k] = max(1, entity_counts[k] // 2)

    return ThreeDRepresentation(
        filename=filename,
        format="IGES",
        backend="pure_python_iges_indexer",
        is_exact_kernel=False,
        topology_counts={"directory_entry_lines": sections.get("D", 0)},
        surface_counts={k: v for k, v in entity_counts.items() if "SURFACE" in k or k in {"PLANE", "TABULATED_CYLINDER"}},
        curve_counts={k: v for k, v in entity_counts.items() if k in {"LINE", "CIRCULAR_ARC", "COMPOSITE_CURVE", "RATIONAL_B_SPLINE_CURVE"}},
        metadata={"section_line_counts": dict(sections)},
        parser_status="PARTIAL_INDEXED" if sections.get("D", 0) > 0 else "UNRECOGNIZED",
        limitations=[
            "IGES parser performs structural directory-entry indexing only.",
            "Exact B-Rep evaluation, bounding boxes, volume, and surface area require an OpenCASCADE kernel.",
        ],
    )
