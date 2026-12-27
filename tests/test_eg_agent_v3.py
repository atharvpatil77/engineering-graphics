"""Comprehensive tests for EG Agent v3.0: 9-family solvers, multi-format exports, and agent orchestration."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from engineering_graphics_ai.drawing import (
    GLOBAL_SCENE_STORE,
    export_dxf,
    export_pdf,
    export_png,
    export_svg,
)
from engineering_graphics_ai.solver.library import SOLVER_CAPABILITIES, solve_v3


def test_all_9_solver_families_registered() -> None:
    families = {s["family"] for s in SOLVER_CAPABILITIES}
    assert families == {
        "points", "lines", "planes", "solids", "sections",
        "development", "curves", "scales", "isometric",
    }


def test_curves_development_sections_planes_solids_scales() -> None:
    # Cycloid
    r_cyc = solve_v3("Construct a cycloid for a generating circle of diameter 40 mm")
    assert r_cyc.matched and r_cyc.family == "curves"
    assert r_cyc.results["base_length_mm"] == pytest.approx(math.pi * 40.0, abs=1e-2)
    assert r_cyc.export_id is not None

    # Involute
    r_inv = solve_v3("Draw an involute of a circle of diameter 50 mm")
    assert r_inv.matched and r_inv.family == "curves"
    assert r_inv.results["string_length_mm"] == pytest.approx(math.pi * 50.0, abs=1e-2)

    # Ellipse
    r_ell = solve_v3("Construct an ellipse with major axis 100 mm and minor axis 60 mm")
    assert r_ell.matched and r_ell.results["eccentricity"] == pytest.approx(0.8, abs=1e-3)

    # Cone development
    r_cone = solve_v3("Develop the lateral surface of a cone of base diameter 40 mm and height 60 mm")
    assert r_cone.matched and r_cone.family == "development"
    expected_slant = math.hypot(20.0, 60.0)
    assert r_cone.results["slant_height_mm"] == pytest.approx(expected_slant, abs=1e-2)
    assert r_cone.results["sector_angle_deg"] == pytest.approx((20.0 / expected_slant) * 360.0, abs=1e-2)

    # Cylinder development
    r_cyl = solve_v3("Develop the surface of a cylinder of diameter 40 mm and height 60 mm")
    assert r_cyl.matched and r_cyl.results["stretch_out_length_mm"] == pytest.approx(math.pi * 40.0, abs=1e-2)

    # Section of cylinder
    r_sec = solve_v3("Section of a cylinder of diameter 40 mm cut at 45 degrees")
    assert r_sec.matched and r_sec.family == "sections"
    assert r_sec.results["major_axis_mm"] == pytest.approx(40.0 / math.cos(math.radians(45)), abs=1e-2)

    # Plane projection
    r_pln = solve_v3("A pentagonal lamina of side 35 mm is inclined at 30 degrees to HP")
    assert r_pln.matched and r_pln.family == "planes"
    assert r_pln.results["foreshortening_factor"] == pytest.approx(math.cos(math.radians(30)), abs=1e-3)

    # Solid projection
    r_sol = solve_v3("A cylinder of base diameter 40 mm and axis height 65 mm resting on HP")
    assert r_sol.matched and r_sol.family == "solids"
    assert r_sol.results["volume_mm3"] == pytest.approx(math.pi * 400.0 * 65.0, abs=1.0)

    # Scale RF
    r_sc = solve_v3("Find representative fraction RF = 1 / 2 plain scale")
    assert r_sc.matched and r_sc.family == "scales"
    assert r_sc.results["rf"] == pytest.approx(0.5, abs=1e-4)


def test_multiformat_drawing_exports_svg_png_pdf_dxf() -> None:
    r = solve_v3(
        "The midpoint M of a straight line AB is 60 mm above HP and 50 mm in front of VP. "
        "The line measures 80 mm in length and is inclined at 30° to HP and 45° to VP."
    )
    assert r.matched and r.export_id and r.max_step >= 4
    scene = GLOBAL_SCENE_STORE.get(r.export_id)
    assert scene is not None

    svg = export_svg(scene)
    assert "<svg" in svg and 'data-step="1"' in svg
    png = export_png(scene)
    assert png.startswith(b"\x89PNG")
    pdf = export_pdf(scene)
    assert pdf.startswith(b"%PDF")
    dxf = export_dxf(scene)
    assert b"SECTION" in dxf and b"OUTLINE" in dxf


def test_v3_api_endpoints_and_downloads() -> None:
    client = TestClient(app)

    rs = client.get("/api/v3/solvers")
    assert rs.status_code == 200
    assert len(rs.json()["solvers"]) == 9

    ra = client.post("/api/v3/agent", json={"question": "Develop the lateral surface of a cone of diameter 40 mm and height 60 mm"})
    assert ra.status_code == 200
    data = ra.json()
    assert data["badge"] == "VERIFIED SOLVER"
    assert data["problem_family"] == "development"
    assert data["export_id"]
    assert data["tool_trace"]

    eid = data["export_id"]
    for fmt, ct in (("svg", "image/svg+xml"), ("png", "image/png"), ("pdf", "application/pdf"), ("dxf", "application/dxf")):
        rexp = client.get(f"/api/v3/exports/{eid}/{fmt}")
        assert rexp.status_code == 200
        assert ct in rexp.headers["content-type"]
        assert len(rexp.content) > 100

    # Verify EG Agent v3.0 branding in /chat and /
    r_chat = client.get("/chat")
    assert r_chat.status_code == 200
    assert "EG AGENT" in r_chat.text and "Understand. Analyze. Guide." in r_chat.text
