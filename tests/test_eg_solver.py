"""Regression tests for the deterministic Engineering Graphics numerical solver."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from engineering_graphics_ai.solver import solve_eg_problem


ACCEPTANCE_QUERY = (
    "The midpoint M of a straight line AB is 60 mm above the Horizontal Plane (HP) "
    "and 50 mm in front of the Vertical Plane (VP). The line measures 80 mm in length "
    "and is inclined at 30° to the HP and 45° to the VP. "
    "1. Draw the Front View and Top View of line AB assuming it lies in the first quadrant. "
    "2. Locate the Horizontal Trace HT and Vertical Trace VT. "
    "3. Determine the exact distances of ends A and B from HP and VP and the distances "
    "of HT and VT from the XY reference line."
)


def test_midpoint_line_acceptance_exact_values() -> None:
    res = solve_eg_problem(ACCEPTANCE_QUERY)
    assert res.matched is True
    assert res.problem_type == "line_projection_midpoint"
    assert res.is_incomplete is False
    assert res.svg_diagram is not None and "<svg" in res.svg_diagram
    assert len(res.ambiguity_notes) >= 1

    r = res.results
    assert r["true_length_mm"] == pytest.approx(80.0, abs=1e-3)
    assert r["front_view_length_mm"] == pytest.approx(56.5685, abs=1e-3)
    assert r["top_view_length_mm"] == pytest.approx(69.2820, abs=1e-3)
    assert r["delta_z_height_mm"] == pytest.approx(40.0, abs=1e-3)
    assert r["delta_y_vp_mm"] == pytest.approx(56.5685, abs=1e-3)
    assert r["delta_x_xy_mm"] == pytest.approx(40.0, abs=1e-3)
    assert r["endpoint_heights_hp_mm"] == pytest.approx([40.0, 80.0], abs=1e-3)
    assert r["endpoint_dists_vp_mm"] == pytest.approx([21.7157, 78.2843], abs=1e-3)
    # Orientation 1: HT 34.8528 behind VP, VT 24.6447 above HP
    assert r["orientation_1_ht_signed_mm"] == pytest.approx(-34.8528, abs=1e-3)
    assert r["orientation_1_vt_signed_mm"] == pytest.approx(24.6447, abs=1e-3)
    # Orientation 2: HT 134.8528 in front of VP, VT 95.3553 above HP
    assert r["orientation_2_ht_signed_mm"] == pytest.approx(134.8528, abs=1e-3)
    assert r["orientation_2_vt_signed_mm"] == pytest.approx(95.3553, abs=1e-3)


def test_incomplete_line_projection_lists_missing_params() -> None:
    res = solve_eg_problem("A straight line measures 80 mm in length and is inclined at 30° to the HP. Find HT and VT.")
    assert res.matched is True
    assert res.is_incomplete is True
    assert any("VP" in p for p in res.missing_parameters)


def test_isometric_scale_numerical() -> None:
    res = solve_eg_problem("Calculate the isometric length for a true length of 100 mm.")
    assert res.matched is True
    assert res.problem_type == "isometric_scale"
    assert res.results["isometric_length_mm"] == pytest.approx(81.6497, abs=1e-2)


def test_point_projection_quadrant() -> None:
    res = solve_eg_problem("A point A is 25 mm above HP and 40 mm in front of VP.")
    assert res.matched is True
    assert res.results["quadrant"] == "First Quadrant"


def test_api_chat_routes_numerical_query_to_solver() -> None:
    client = TestClient(app)
    resp = client.post("/api/chat", json={"question": ACCEPTANCE_QUERY})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["source"] in ("deterministic_solver", "deterministic_solver_v3")
    assert data["svg_diagram"] and "<svg" in data["svg_diagram"]
    assert "56.5685" in data["answer"]
    assert "134.8528" in data["answer"]
