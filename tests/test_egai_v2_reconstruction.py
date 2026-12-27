"""Comprehensive tests for reconstructed EG-AI v2 capabilities."""

from __future__ import annotations

import io
import struct

import ezdxf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from engineering_graphics_ai.cad import (
    analyze_dxf_bytes,
    analyze_iges_bytes,
    analyze_step_bytes,
    analyze_stl_bytes,
    detect_dwg,
)
from engineering_graphics_ai.dataset.cad_manifest import (
    CADAssetFile,
    CADDatasetManifest,
    PairedCADSample,
)
from engineering_graphics_ai.intelligence import CorrespondenceConfig, compare_2d_and_3d
from engineering_graphics_ai.knowledge_autocad import (
    is_autocad_query,
    load_autocad_procedures,
    retrieve_autocad_procedures,
)
from engineering_graphics_ai.reasoning import build_unified_representation
from engineering_graphics_ai.representation.models import (
    BoundingBox2D,
    BoundingBox3D,
    CircleFeature2D,
    CylinderFeature3D,
    FindingVerdict,
    LineSegment2D,
    ThreeDRepresentation,
    TwoDRepresentation,
    Verdict,
)
from engineering_graphics_ai.verification import verify_drawing
from engineering_graphics_ai.visual import inspect_visual_bytes, validate_visual_upload


def _make_sample_dxf_bytes(include_circle: bool = True, diameter: float = 20.0, length: float = 60.0) -> bytes:
    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4  # mm
    doc.layers.add("OUTLINE")
    doc.layers.add("CENTER", linetype="DASHED")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (length, 0), (length, diameter), (0, diameter)], close=True, dxfattribs={"layer": "OUTLINE"})
    msp.add_line((0, diameter / 2), (length, diameter / 2), dxfattribs={"layer": "CENTER"})
    if include_circle:
        msp.add_circle((length + diameter, diameter / 2), radius=diameter / 2, dxfattribs={"layer": "OUTLINE"})
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def _make_sample_step_bytes(radius: float = 10.0, length: float = 60.0) -> bytes:
    text = f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Synthetic cylinder test'),'2;1');
FILE_NAME('cyl.stp','2026-01-01',('EG-AI'),('Test'),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#2 = CARTESIAN_POINT('',(0.,0.,0.));
#3 = CARTESIAN_POINT('',({length},{radius},{radius}));
#4 = CARTESIAN_POINT('',(0.,{-radius},{-radius}));
#5 = DIRECTION('',(1.,0.,0.));
#6 = DIRECTION('',(0.,0.,1.));
#7 = AXIS2_PLACEMENT_3D('',#2,#5,#6);
#8 = CYLINDRICAL_SURFACE('',#7,{radius});
#9 = CIRCLE('',#7,{radius});
#10 = PLANE('',#7);
#11 = MANIFOLD_SOLID_BREP('Body',#12);
ENDSEC;
END-ISO-10303-21;
"""
    return text.encode("utf-8")


def _make_sample_png_bytes(size: tuple[int, int] = (256, 256)) -> bytes:
    img = Image.new("RGB", size, color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_ascii_stl_bytes() -> bytes:
    return b"""solid cube
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 10 0 0
      vertex 10 10 0
    endloop
  endfacet
endsolid cube
"""


def test_autocad_extension_loads_and_retrieves() -> None:
    procs = load_autocad_procedures()
    assert len(procs) >= 20
    assert is_autocad_query("How do I use FILLET in AutoCAD?")
    matches = retrieve_autocad_procedures("How do I use FILLET to round a corner?", top_k=3, procedures=procs)
    assert matches and matches[0][0].command == "FILLET"


def test_dxf_analysis_and_verification() -> None:
    dxf_bytes = _make_sample_dxf_bytes(include_circle=True, diameter=20.0, length=60.0)
    rep = analyze_dxf_bytes(dxf_bytes, filename="part.dxf")
    assert rep.parser_status == "PARSED"
    assert rep.units == "MILLIMETERS"
    assert len(rep.circles) == 1
    assert rep.centerline_count >= 1
    assert rep.closed_profile_count >= 2

    findings = verify_drawing(cad_2d=rep)
    by_id = {f.rule_id: f for f in findings}
    assert by_id["SP46-UNIT-001"].verdict == FindingVerdict.PASS
    assert by_id["SP46-CL-001"].verdict == FindingVerdict.PASS
    assert by_id["SP46-DIM-001"].verdict == FindingVerdict.WARN


def test_dwg_detector_is_honest() -> None:
    info = detect_dwg(b"AC1032" + b"\x00" * 32, filename="sample.dwg")
    assert info["dwg_header_recognized"] is True
    assert info["geometry_parsed"] is False
    assert info["parser_status"] == "HEADER_ONLY_UNSUPPORTED_GEOMETRY"


def test_step_stl_iges_analyzers() -> None:
    step = analyze_step_bytes(_make_sample_step_bytes(radius=10.0, length=60.0), filename="cyl.stp")
    assert step.parser_status == "PARTIAL_INDEXED"
    assert step.units == "MILLIMETERS"
    assert len(step.cylinders) == 1
    assert step.cylinders[0].radius == pytest.approx(10.0)
    assert step.bbox is not None and step.bbox.is_exact_brep is False
    assert step.bbox.method == "APPROXIMATE_CARTESIAN_EXTREMA"
    assert step.volume is None

    stl = analyze_stl_bytes(_make_ascii_stl_bytes(), filename="tri.stl")
    assert stl.parser_status == "PARSED"
    assert stl.bbox is not None

    iges = analyze_iges_bytes(b" " * 72 + b"D" + b"       1\n", filename="part.igs")
    assert iges.format == "IGES"


def test_visual_validation_rejects_bad_magic_and_accepts_png() -> None:
    with pytest.raises(ValueError, match="magic bytes"):
        validate_visual_upload("fake.png", b"not-a-png")
    with pytest.raises(ValueError, match="Unsupported visual"):
        validate_visual_upload("malware.exe", b"MZ")
    obs, imgs = inspect_visual_bytes("ok.png", _make_sample_png_bytes((300, 200)))
    assert obs.width == 300 and obs.height == 200
    assert len(imgs) == 1


def test_lateral_cylinder_reconstruction_progression() -> None:
    dxf_lat = analyze_dxf_bytes(_make_sample_dxf_bytes(include_circle=False, diameter=20.0, length=60.0))
    step = analyze_step_bytes(_make_sample_step_bytes(radius=10.0, length=60.0))

    r_cons = compare_2d_and_3d(dxf_lat, step, CorrespondenceConfig(variant="conservative"))
    r_strong = compare_2d_and_3d(dxf_lat, step, CorrespondenceConfig(variant="strong_feature"))
    r_lat = compare_2d_and_3d(dxf_lat, step, CorrespondenceConfig(variant="lateral_cylinder"))
    r_spatial = compare_2d_and_3d(dxf_lat, step, CorrespondenceConfig(variant="spatial_orientation"))

    assert r_cons.overall_verdict == Verdict.UNDETERMINED
    assert r_strong.overall_verdict == Verdict.UNDETERMINED
    assert r_lat.overall_verdict == Verdict.MATCH
    assert r_spatial.overall_verdict == Verdict.MATCH
    assert len(r_lat.lateral_matches) >= 1


def test_contradiction_veto_and_dense_slot_rejection() -> None:
    # Mismatched circle diameter triggers contradiction veto even with matching sheet aspect
    c2 = TwoDRepresentation(
        filename="bad.dxf",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        circles=[CircleFeature2D(cx=10, cy=10, radius=15.0)],
        bbox=BoundingBox2D(min_x=0, min_y=0, max_x=60, max_y=20),
    )
    c3 = ThreeDRepresentation(
        filename="ref.stp",
        format="STEP",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        cylinders=[CylinderFeature3D(radius=10.0)],
        bbox=BoundingBox3D(min_x=0, min_y=0, min_z=0, max_x=60, max_y=20, max_z=20),
    )
    rep = compare_2d_and_3d(c2, c3, CorrespondenceConfig(variant="spatial_orientation"))
    assert rep.overall_verdict == Verdict.MISMATCH
    assert rep.contradictions

    # Dense parallel lines without circles must not produce false acceptance
    dense = [LineSegment2D(x1=0, y1=i * 2.0, x2=50, y2=i * 2.0) for i in range(140)]
    dense += [LineSegment2D(x1=0, y1=i * 2.0 + 0.5, x2=50, y2=i * 2.0 + 0.5) for i in range(140)]
    c2_dense = TwoDRepresentation(filename="slots.dxf", units="MILLIMETERS", unit_scale_to_mm=1.0, lines=dense)
    rep_dense = compare_2d_and_3d(c2_dense, c3, CorrespondenceConfig(variant="spatial_orientation"))
    assert rep_dense.overall_verdict != Verdict.MATCH


def test_manifest_leakage_detection() -> None:
    f = CADAssetFile(file_type="STEP", relative_path="a.stp", sha256="abc123", size_bytes=10)
    m = CADDatasetManifest(
        dataset_name="test",
        samples=[
            PairedCADSample(sample_id="s1", source="t", source_url="http://x", split="dev", pairing_evidence="e", files=[f]),
            PairedCADSample(sample_id="s2", source="t", source_url="http://x", split="test_fresh", pairing_evidence="e", files=[f]),
        ],
    )
    errs = m.check_no_split_leakage()
    assert len(errs) == 1 and "leakage" in errs[0].lower()


def test_unified_pipeline_and_api_routes() -> None:
    dxf_bytes = _make_sample_dxf_bytes(include_circle=True, diameter=20.0, length=60.0)
    step_bytes = _make_sample_step_bytes(radius=10.0, length=60.0)
    png_bytes = _make_sample_png_bytes((256, 256))

    rep, imgs = build_unified_representation(
        visual_file=("view.png", png_bytes),
        dxf_file=("part.dxf", dxf_bytes),
        cad_3d_file=("part.stp", step_bytes),
    )
    assert len(imgs) == 1
    assert rep.correspondence is not None
    assert rep.correspondence.overall_verdict == Verdict.MATCH

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["autocad_procedures_indexed"] >= 20

    r_img = client.post("/api/image_chat", files={"file": ("view.png", png_bytes, "image/png")}, data={"question": "What views?"})
    assert r_img.status_code == 200
    assert r_img.json()["images_prepared_count"] == 1

    r_dxf = client.post("/api/analyze_dxf", files={"file": ("part.dxf", dxf_bytes, "application/dxf")})
    assert r_dxf.status_code == 200
    assert r_dxf.json()["cad_2d"]["units"] == "MILLIMETERS"

    r_step = client.post("/api/analyze_step", files={"file": ("part.stp", step_bytes, "application/step")})
    assert r_step.status_code == 200
    assert r_step.json()["cad_3d"]["format"] == "STEP"

    r_dwg = client.post("/api/analyze_model", files={"file": ("legacy.dwg", b"AC1032" + b"\x00" * 16, "application/octet-stream")})
    assert r_dwg.status_code == 200
    assert r_dwg.json()["dwg"]["geometry_parsed"] is False

    r_comb = client.post(
        "/api/analyze_drawing",
        files={
            "image_file": ("view.png", png_bytes, "image/png"),
            "dxf_file": ("part.dxf", dxf_bytes, "application/dxf"),
            "cad_3d_file": ("part.stp", step_bytes, "application/step"),
        },
        data={"variant": "spatial_orientation"},
    )
    assert r_comb.status_code == 200
    assert r_comb.json()["representation"]["correspondence"]["overall_verdict"] == "MATCH"
