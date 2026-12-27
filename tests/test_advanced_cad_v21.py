"""Comprehensive tests for EG-AI v2.1 Advanced CAD Intelligence."""

from __future__ import annotations

import io
import math

import ezdxf
import pytest
import trimesh
from fastapi.testclient import TestClient

from app.main import app
from engineering_graphics_ai.cad.backend import (
    analyze_cad_with_backend,
    is_ocp_available,
    tessellate_for_preview,
)
from engineering_graphics_ai.cad.cache import ContentHashCache
from engineering_graphics_ai.cad.dxf_analyzer import analyze_dxf_bytes
from engineering_graphics_ai.cad.features import recognize_features_from_brep_data
from engineering_graphics_ai.cad.projection import project_cad_to_2d
from engineering_graphics_ai.cad.stl_advanced import analyze_stl_advanced
from engineering_graphics_ai.intelligence.spatial_correspondence import (
    compare_spatial_4axis,
    normalized_chamfer_distance,
)
from engineering_graphics_ai.knowledge_autocad import (
    load_autocad_procedures,
    retrieve_autocad_procedures,
)
from engineering_graphics_ai.representation.models import (
    CircleFeature2D,
    CylinderFeature3D,
    LineSegment2D,
    ThreeDRepresentation,
    TwoDRepresentation,
    Verdict,
)


def _make_ocp_box_with_hole_step() -> bytes:
    import os
    import tempfile

    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    box = BRepPrimAPI_MakeBox(40.0, 30.0, 10.0).Shape()
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20.0, 15.0, -1.0), gp_Dir(0, 0, 1)), 5.0, 12.0).Shape()
    part = BRepAlgoAPI_Cut(box, cyl).Shape()

    writer = STEPControl_Writer()
    writer.Transfer(part, STEPControl_AsIs)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".stp") as tmp:
        path = tmp.name
    try:
        writer.Write(path)
        with open(path, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


@pytest.mark.skipif(not is_ocp_available(), reason="OpenCASCADE (OCP) not installed")
def test_ocp_exact_brep_volume_area_bbox_and_features() -> None:
    step_bytes = _make_ocp_box_with_hole_step()
    res = analyze_cad_with_backend(step_bytes, "plate_hole.stp", "STEP", use_cache=True)
    assert res["is_exact_kernel"] is True
    assert res["execution_mode"] == "geometry_kernel_exact"
    assert res["validity"]["is_valid_brep"] is True

    # Expected volume = 40*30*10 - pi*5^2*10 = 12000 - 785.398 = 11214.602 mm^3
    expected_vol = 40.0 * 30.0 * 10.0 - math.pi * (5.0 ** 2) * 10.0
    assert res["mass_properties"]["volume"] == pytest.approx(expected_vol, rel=1e-3)
    assert res["mass_properties"]["physical_mass"] is None

    bbox = res["representation"]["bbox"]
    assert bbox["is_exact_brep"] is True
    assert bbox["max_x"] - bbox["min_x"] == pytest.approx(40.0, abs=1e-2)
    assert bbox["max_y"] - bbox["min_y"] == pytest.approx(30.0, abs=1e-2)
    assert bbox["max_z"] - bbox["min_z"] == pytest.approx(10.0, abs=1e-2)

    assert len(res["features"]) >= 1
    assert any("HOLE" in f["classification"] for f in res["features"])

    # Second call hits SHA-256 cache
    res2 = analyze_cad_with_backend(step_bytes, "plate_hole.stp", "STEP", use_cache=True)
    assert res2["cache_hit"] is True


@pytest.mark.skipif(not is_ocp_available(), reason="OpenCASCADE (OCP) not installed")
def test_ocp_hlr_projection_and_preview_mesh() -> None:
    step_bytes = _make_ocp_box_with_hole_step()
    proj = project_cad_to_2d(step_bytes, "STEP", view_name="top", include_hidden=True)
    assert proj["supported"] is True
    assert proj["visible_edge_count"] >= 4
    assert "<svg" in proj["svg"]

    mesh = tessellate_for_preview(step_bytes, "STEP", linear_deflection=0.2)
    assert mesh["supported"] is True
    assert mesh["vertex_count"] > 0 and mesh["triangle_count"] > 0


def test_content_hash_cache_behavior() -> None:
    cache = ContentHashCache(max_entries=2)
    v1, h1 = cache.get_or_compute("ns", b"abc", lambda: 42)
    v2, h2 = cache.get_or_compute("ns", b"abc", lambda: 99)
    assert v1 == 42 and h1 is False
    assert v2 == 42 and h2 is True


def test_advanced_stl_diagnostics() -> None:
    box = trimesh.creation.box(extents=[20.0, 10.0, 5.0])
    buf = io.BytesIO()
    box.export(buf, file_type="stl")
    res = analyze_stl_advanced(buf.getvalue(), filename="box.stl", user_units="MILLIMETERS")
    assert res["mesh_quality"]["is_watertight"] is True
    assert res["mesh_quality"]["boundary_edges"] == 0
    assert res["mesh_quality"]["non_manifold_edges"] == 0
    assert res["representation"]["volume"] == pytest.approx(1000.0, rel=1e-3)


def test_feature_recognition_does_not_assume_all_cylinders_are_holes() -> None:
    feats = recognize_features_from_brep_data([
        {"id": "F1", "surface_type": "CYLINDER", "radius": 8.0, "is_concave": False, "axis": [0, 0, 1], "origin": [0, 0, 0]},
        {"id": "F2", "surface_type": "CYLINDER", "radius": 5.0, "is_concave": None, "axis": [0, 0, 1], "origin": [20, 0, 0]},
    ])
    classes = {f.classification for f in feats}
    assert "CYLINDRICAL_BOSS_OR_SHAFT" in classes
    assert "UNDETERMINED_CYLINDRICAL_SURFACE" in classes


def test_spatial_4axis_separates_shape_from_dimension() -> None:
    c2 = TwoDRepresentation(
        filename="scaled.dxf",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        circles=[CircleFeature2D(cx=10, cy=10, radius=10.0)],  # D=20
        lines=[
            LineSegment2D(x1=0, y1=0, x2=40, y2=0),
            LineSegment2D(x1=40, y1=0, x2=40, y2=20),
            LineSegment2D(x1=40, y1=20, x2=0, y2=20),
            LineSegment2D(x1=0, y1=20, x2=0, y2=0),
        ],
        dimensions_mm=[200.0, 400.0],  # Contradictory independent physical dimension!
    )
    c3 = ThreeDRepresentation(
        filename="ref.stp",
        format="STEP",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        cylinders=[CylinderFeature3D(radius=10.0)],
    )
    rep = compare_spatial_4axis(c2, c3)
    assert rep.shape_correspondence == Verdict.MATCH
    assert rep.dimensional_correspondence == Verdict.MISMATCH
    assert rep.overall_verdict == Verdict.MISMATCH

    # Normalized Chamfer distance of identical rectangles is ~0
    rect = [[0, 0, 10, 0], [10, 0, 10, 5], [10, 5, 0, 5], [0, 5, 0, 0]]
    assert normalized_chamfer_distance(rect, rect) == pytest.approx(0.0, abs=1e-4)


def test_expanded_autocad_kb_80_procedures() -> None:
    procs = load_autocad_procedures()
    assert len(procs) >= 75
    m1 = retrieve_autocad_procedures("How do I use VIEWBASE to generate orthographic views?", top_k=3, procedures=procs)
    assert m1 and m1[0][0].command == "VIEWBASE"
    m2 = retrieve_autocad_procedures("How do I export a closed solid using MASSPROP or STEPOUT?", top_k=5, procedures=procs)
    assert any("MASSPROP" in p.commands or "STEPOUT" in p.commands for p, _ in m2)


@pytest.mark.skipif(not is_ocp_available(), reason="OpenCASCADE (OCP) not installed")
def test_v21_api_endpoints_and_viewer_route() -> None:
    client = TestClient(app)
    r_view = client.get("/viewer")
    assert r_view.status_code == 200
    assert "Three" in r_view.text or "three" in r_view.text

    step_bytes = _make_ocp_box_with_hole_step()
    r_brep = client.post("/api/cad/analyze_brep", files={"file": ("plate.stp", step_bytes, "application/step")})
    assert r_brep.status_code == 200
    assert r_brep.json()["is_exact_kernel"] is True

    r_proj = client.post("/api/cad/project_svg", files={"file": ("plate.stp", step_bytes, "application/step")}, data={"view_name": "front"})
    assert r_proj.status_code == 200
    assert r_proj.json()["supported"] is True

    r_mesh = client.post("/api/cad/preview_mesh", files={"file": ("plate.stp", step_bytes, "application/step")})
    assert r_mesh.status_code == 200
    assert r_mesh.json()["supported"] is True

    r_stats = client.get("/api/cad/cache_stats")
    assert r_stats.status_code == 200
    assert r_stats.json()["entries"] >= 1
