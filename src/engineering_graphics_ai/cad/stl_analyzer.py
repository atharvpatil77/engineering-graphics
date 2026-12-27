"""STL mesh analyzer using trimesh with pure-Python binary/ASCII fallback."""

from __future__ import annotations

import io
import struct
from typing import Any

from engineering_graphics_ai.representation.models import BoundingBox3D, ThreeDRepresentation


def analyze_stl_bytes(data: bytes, filename: str = "model.stl") -> ThreeDRepresentation:
    """Parse STL mesh bytes and extract verified mesh geometry metrics."""
    try:
        import trimesh  # type: ignore[import-not-found]

        mesh = trimesh.load(io.BytesIO(data), file_type="stl", force="mesh")
        if hasattr(mesh, "vertices") and len(mesh.vertices) > 0:
            bounds = mesh.bounds
            bbox = BoundingBox3D(
                min_x=float(bounds[0][0]),
                min_y=float(bounds[0][1]),
                min_z=float(bounds[0][2]),
                max_x=float(bounds[1][0]),
                max_y=float(bounds[1][1]),
                max_z=float(bounds[1][2]),
                method="EXACT_MESH_VERTEX_BOUNDS",
                is_exact_brep=False,
            )
            watertight = bool(mesh.is_watertight)
            volume = float(mesh.volume) if watertight else None
            area = float(mesh.area)
            return ThreeDRepresentation(
                filename=filename,
                format="STL",
                backend="trimesh",
                is_exact_kernel=True,
                units="UNITLESS_STL",
                topology_counts={
                    "vertices": int(len(mesh.vertices)),
                    "faces": int(len(mesh.faces)),
                    "edges": int(len(mesh.edges_unique)),
                },
                bbox=bbox,
                volume=volume,
                surface_area=area,
                is_watertight=watertight,
                parser_status="PARSED",
                limitations=[
                    "STL stores triangulated mesh facets only (no exact B-Rep analytical surfaces, cylinders, or units).",
                    *([] if watertight else ["Mesh is not watertight; volume is intentionally omitted."]),
                ],
            )
    except ImportError:
        pass
    except Exception:
        pass

    return _pure_python_stl_parse(data, filename)


def _pure_python_stl_parse(data: bytes, filename: str) -> ThreeDRepresentation:
    """Fallback pure-Python binary/ASCII STL vertex and triangle parser."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    tri_count = 0

    if len(data) >= 84:
        expected_tri = struct.unpack("<I", data[80:84])[0]
        if 84 + expected_tri * 50 == len(data):
            tri_count = expected_tri
            for i in range(tri_count):
                offset = 84 + i * 50 + 12  # skip normal
                vals = struct.unpack("<9f", data[offset : offset + 36])
                xs.extend((vals[0], vals[3], vals[6]))
                ys.extend((vals[1], vals[4], vals[7]))
                zs.extend((vals[2], vals[5], vals[8]))

    if tri_count == 0:
        text = data.decode("utf-8", errors="ignore")
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("vertex "):
                parts = s.split()
                if len(parts) >= 4:
                    xs.append(float(parts[1]))
                    ys.append(float(parts[2]))
                    zs.append(float(parts[3]))
            elif s.startswith("endfacet"):
                tri_count += 1

    bbox = None
    if xs and ys and zs:
        bbox = BoundingBox3D(
            min_x=min(xs),
            min_y=min(ys),
            min_z=min(zs),
            max_x=max(xs),
            max_y=max(ys),
            max_z=max(zs),
            method="EXACT_MESH_VERTEX_BOUNDS",
            is_exact_brep=False,
        )

    return ThreeDRepresentation(
        filename=filename,
        format="STL",
        backend="pure_python_stl_fallback",
        is_exact_kernel=False,
        units="UNITLESS_STL",
        topology_counts={"faces": tri_count, "vertices_raw": len(xs)},
        bbox=bbox,
        parser_status="PARSED" if tri_count > 0 else "EMPTY_OR_INVALID",
        limitations=[
            "STL stores triangulated mesh facets only (no exact B-Rep analytical surfaces or units).",
            "Install trimesh for watertightness checks, exact surface area, and closed-mesh volume.",
        ],
    )
