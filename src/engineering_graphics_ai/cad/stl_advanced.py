"""Advanced trimesh-based STL mesh intelligence and non-destructive validity reporting."""

from __future__ import annotations

import io
from typing import Any

import numpy as np

from engineering_graphics_ai.cad.stl_analyzer import _pure_python_stl_parse
from engineering_graphics_ai.representation.models import BoundingBox3D, ThreeDRepresentation


def analyze_stl_advanced(
    data: bytes,
    filename: str = "model.stl",
    user_units: str = "UNITLESS_STL",
) -> dict[str, Any]:
    """Perform deep STL topology, validity, and feature-inference diagnostics.

    Never silently modifies source meshes and never assumes STL contains physical units.
    """
    try:
        import trimesh

        mesh = trimesh.load(io.BytesIO(data), file_type="stl", force="mesh")
        if not hasattr(mesh, "vertices") or len(mesh.vertices) == 0:
            raise ValueError("Empty STL mesh")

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
        winding_consistent = bool(mesh.is_winding_consistent)
        volume = float(mesh.volume) if watertight else None
        area = float(mesh.area)

        # Connected components
        try:
            components = len(mesh.split(only_watertight=False))
        except Exception:
            components = 1

        # Edge multiplicity diagnostics (boundary edges have count==1, non-manifold >2)
        try:
            edge_counts = np.bincount(mesh.edges_unique_inverse)
            boundary_edges = int(np.sum(edge_counts == 1))
            non_manifold_edges = int(np.sum(edge_counts > 2))
        except Exception:
            boundary_edges = 0
            non_manifold_edges = 0

        # Duplicate faces & degenerate triangles
        try:
            sorted_faces = np.sort(mesh.faces, axis=1)
            _, counts = np.unique(sorted_faces, axis=0, return_counts=True)
            duplicate_faces = int(np.sum(counts > 1))
        except Exception:
            duplicate_faces = 0

        try:
            degenerate_triangles = int(np.sum(mesh.area_faces <= 1e-12))
        except Exception:
            degenerate_triangles = 0

        # Duplicate vertices (quantized to 1e-6)
        try:
            q_verts = np.round(mesh.vertices, 6)
            unique_verts = len(np.unique(q_verts, axis=0))
            duplicate_vertices = int(len(mesh.vertices) - unique_verts)
        except Exception:
            duplicate_vertices = 0

        recommendations: list[str] = []
        if not watertight:
            recommendations.append("Mesh is not watertight; close open boundary edges before slicing or computing volume.")
        if boundary_edges > 0:
            recommendations.append(f"Detected {boundary_edges} open boundary edge(s).")
        if non_manifold_edges > 0:
            recommendations.append(f"Detected {non_manifold_edges} non-manifold edge(s) shared by >2 faces.")
        if not winding_consistent:
            recommendations.append("Inconsistent face normal winding detected; unify normals before export.")
        if degenerate_triangles > 0:
            recommendations.append(f"Detected {degenerate_triangles} degenerate (near-zero area) triangle(s).")
        if duplicate_faces > 0:
            recommendations.append(f"Detected {duplicate_faces} duplicate triangle face(s).")

        # Symmetry hint based on vertex centroid vs bbox center
        centroid = mesh.centroid
        bbox_center = (bounds[0] + bounds[1]) * 0.5
        extents = np.maximum(bounds[1] - bounds[0], 1e-9)
        sym_axes = []
        for idx, axis_name in enumerate(("X", "Y", "Z")):
            if abs(centroid[idx] - bbox_center[idx]) / extents[idx] < 0.02:
                sym_axes.append(f"Centroid balanced along {axis_name}-axis (weak symmetry hint, not verified mirror symmetry).")

        rep = ThreeDRepresentation(
            filename=filename,
            format="STL",
            backend="trimesh_advanced",
            is_exact_kernel=False,  # Mesh-only, not analytical B-Rep
            units=user_units,
            unit_scale_to_mm=1.0 if user_units == "MILLIMETERS" else None,
            topology_counts={
                "vertices": int(len(mesh.vertices)),
                "faces": int(len(mesh.faces)),
                "edges": int(len(mesh.edges_unique)),
                "connected_components": components,
                "boundary_edges": boundary_edges,
                "non_manifold_edges": non_manifold_edges,
                "duplicate_vertices": duplicate_vertices,
                "duplicate_faces": duplicate_faces,
                "degenerate_triangles": degenerate_triangles,
            },
            bbox=bbox,
            volume=volume,
            surface_area=area,
            is_watertight=watertight,
            symmetry_hints=sym_axes,
            parser_status="PARSED",
            limitations=[
                "STL contains triangulated facets only (no analytical cylinders/planes/NURBS).",
                "STL files carry no reliable physical unit metadata; units reflect user declaration only.",
                "Source mesh was NOT modified or repaired in place.",
            ],
        )
        return {
            "representation": rep.model_dump(),
            "mesh_quality": {
                "is_watertight": watertight,
                "is_winding_consistent": winding_consistent,
                "connected_components": components,
                "boundary_edges": boundary_edges,
                "non_manifold_edges": non_manifold_edges,
                "duplicate_vertices": duplicate_vertices,
                "duplicate_faces": duplicate_faces,
                "degenerate_triangles": degenerate_triangles,
                "centroid": [round(float(c), 6) for c in centroid],
                "repair_recommendations": recommendations,
            },
        }
    except Exception:
        base = _pure_python_stl_parse(data, filename)
        return {
            "representation": base.model_dump(),
            "mesh_quality": {"repair_recommendations": ["Install trimesh for full mesh topology diagnostics."]},
        }
