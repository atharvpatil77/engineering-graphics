"""Tests for v4.0 local CPU OCR screenshot-to-solver and expanded curve solvers."""

from __future__ import annotations

import io
import math

import pytest
from PIL import Image, ImageDraw, ImageFont

from engineering_graphics_ai.solver.library import solve_v3
from engineering_graphics_ai.visual.ocr import extract_text_local_ocr, is_ocr_available


def test_expanded_curves_epicycloid_hypocycloid_parabola_hyperbola_spirals() -> None:
    r_epi = solve_v3("Construct an epicycloid for generating diameter 40 mm and directing diameter 120 mm")
    assert r_epi.matched and r_epi.title == "Epicycloid"
    assert r_epi.results["included_angle_deg"] == pytest.approx(120.0, abs=1e-2)

    r_hypo = solve_v3("Construct a hypocycloid for generating diameter 30 mm and directing diameter 120 mm")
    assert r_hypo.matched and r_hypo.title == "Hypocycloid"
    assert r_hypo.results["included_angle_deg"] == pytest.approx(90.0, abs=1e-2)

    r_par = solve_v3("Draw a parabola with focus distance 50 mm")
    assert r_par.matched and r_par.title == "Parabola"
    assert r_par.results["eccentricity"] == pytest.approx(1.0, abs=1e-4)

    r_hyp = solve_v3("Draw a hyperbola with focus distance 50 mm and e = 1.5")
    assert r_hyp.matched and r_hyp.title == "Hyperbola"
    assert r_hyp.results["eccentricity"] == pytest.approx(1.5, abs=1e-4)

    r_arch = solve_v3("Construct an Archimedean spiral from 10 mm to 60 mm")
    assert r_arch.matched and r_arch.title == "Archimedean Spiral"
    assert r_arch.results["r_end_mm"] == pytest.approx(60.0, abs=0.5)

    r_log = solve_v3("Construct a logarithmic spiral starting at 10 mm")
    assert r_log.matched and r_log.title == "Logarithmic Spiral"
    assert r_log.results["r_end_mm"] > 10.0


@pytest.mark.skipif(not is_ocr_available(), reason="rapidocr-onnxruntime not installed")
def test_local_ocr_screenshot_to_deterministic_solver() -> None:
    img = Image.new("RGB", (760, 140), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    draw.text((20, 45), "Develop the lateral surface of a cone of diameter 40 mm and height 60 mm.", fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    ocr = extract_text_local_ocr(buf.getvalue())
    assert ocr["available"] is True
    assert ocr["mean_confidence"] >= 0.8
    assert "cone" in ocr["text"].lower()

    res = solve_v3(ocr["text"])
    assert res.matched is True
    assert res.family == "development"
    assert res.results["slant_height_mm"] == pytest.approx(math.hypot(20.0, 60.0), abs=1e-2)
    assert res.export_id is not None
