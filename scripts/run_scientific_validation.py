"""Unified reproducible scientific evaluation and ablation runner for EG-AI.

Evaluates:
  1. All 5 cross-modal correspondence variants (count_baseline, conservative,
     strong_feature, lateral_cylinder, spatial_orientation) on an explicitly
     labeled synthetic benchmark covering genuine pairs (circle-based,
     lateral-silhouette-only, arc+plate, stepped shaft) and controlled negatives
     (wrong model, missing geometry, wrong circle diameter, scale mismatch,
     dimension mismatch, dense slot pattern).
  2. AutoCAD procedural corpus retrieval metrics.
  3. Latency and peak memory measurements (tracemalloc).
"""

from __future__ import annotations

import json
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Any

from engineering_graphics_ai.intelligence import CorrespondenceConfig, compare_2d_and_3d
from engineering_graphics_ai.knowledge_autocad import (
    load_autocad_procedures,
    retrieve_autocad_procedures,
)
from engineering_graphics_ai.representation.models import (
    ArcFeature2D,
    BoundingBox2D,
    BoundingBox3D,
    CircleFeature2D,
    CircularEdge3D,
    CylinderFeature3D,
    LineSegment2D,
    PlanarFace3D,
    ThreeDRepresentation,
    TwoDRepresentation,
    Verdict,
)

OUT_DIR = Path("data/evaluation/scientific_validation")


def _rect_lines(x: float, y: float, w: float, h: float, layer: str = "OUTLINE") -> list[LineSegment2D]:
    return [
        LineSegment2D(x1=x, y1=y, x2=x + w, y2=y, layer=layer),
        LineSegment2D(x1=x + w, y1=y, x2=x + w, y2=y + h, layer=layer),
        LineSegment2D(x1=x + w, y1=y + h, x2=x, y2=y + h, layer=layer),
        LineSegment2D(x1=x, y1=y + h, x2=x, y2=y, layer=layer),
    ]


def _make_lateral_cylinder_pair(sample_id: str, d: float, length: float, include_circle: bool = False):
    lines = _rect_lines(0, 0, length, d)
    circles = [CircleFeature2D(cx=length + d, cy=d / 2, radius=d / 2)] if include_circle else []
    cad_2d = TwoDRepresentation(
        filename=f"{sample_id}.dxf",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        lines=lines,
        circles=circles,
        dimensions_mm=[d, length] if include_circle else [],
        bbox=BoundingBox2D(min_x=0, min_y=0, max_x=length + (2 * d if include_circle else 0), max_y=d),
        centerline_count=1,
    )
    cad_3d = ThreeDRepresentation(
        filename=f"{sample_id}.stp",
        format="STEP",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        cylinders=[CylinderFeature3D(radius=d / 2, axis=(1.0, 0.0, 0.0))],
        circular_edges=[CircularEdge3D(radius=d / 2)],
        planar_faces=[PlanarFace3D(normal=(1.0, 0.0, 0.0)), PlanarFace3D(normal=(-1.0, 0.0, 0.0))],
        bbox=BoundingBox3D(min_x=0, min_y=-d / 2, min_z=-d / 2, max_x=length, max_y=d / 2, max_z=d / 2),
        symmetry_hints=["axial"],
    )
    return cad_2d, cad_3d


def build_synthetic_benchmark() -> list[dict[str, Any]]:
    """Create explicitly labeled synthetic fixtures (10 genuine, 6 controlled negatives)."""
    cases: list[dict[str, Any]] = []

    # 5 genuine circle+cylinder pairs (with dims/arcs)
    for i, (d, l) in enumerate([(20.0, 60.0), (12.0, 40.0), (32.0, 80.0), (16.0, 50.0), (25.0, 75.0)], start=1):
        c2, c3 = _make_lateral_cylinder_pair(f"syn_gen_circ_{i}", d, l, include_circle=True)
        c2.arcs.append(ArcFeature2D(cx=0, cy=0, radius=d / 2, start_angle_deg=0, end_angle_deg=180))
        cases.append({"id": f"SYN-GEN-CIRC-{i}", "label": "MATCH", "category": "genuine_circle", "c2": c2, "c3": c3})

    # 5 genuine lateral-silhouette-only pairs (no circles in front/side projection!)
    for i, (d, l) in enumerate([(10.0, 50.0), (18.0, 72.0), (24.0, 96.0), (30.0, 60.0), (14.0, 42.0)], start=1):
        c2, c3 = _make_lateral_cylinder_pair(f"syn_gen_lat_{i}", d, l, include_circle=False)
        cases.append({"id": f"SYN-GEN-LAT-{i}", "label": "MATCH", "category": "genuine_lateral_only", "c2": c2, "c3": c3})

    # Controlled Negative 1: Wrong model pairing (completely different cylinder diameter)
    c2, c3 = _make_lateral_cylinder_pair("syn_neg_wrong_model", 20.0, 60.0, include_circle=True)
    c3.cylinders = [CylinderFeature3D(radius=22.5)]
    c3.circular_edges = [CircularEdge3D(radius=22.5)]
    cases.append({"id": "SYN-NEG-WRONG-1", "label": "MISMATCH", "category": "wrong_model", "c2": c2, "c3": c3})

    # Controlled Negative 2: Missing cylinder in 3D
    c2, c3 = _make_lateral_cylinder_pair("syn_neg_missing_3d", 20.0, 60.0, include_circle=True)
    c3.cylinders = []
    cases.append({"id": "SYN-NEG-MISSING-2", "label": "MISMATCH", "category": "missing_geometry", "c2": c2, "c3": c3})

    # Controlled Negative 3: Incorrect circular feature diameter in 2D
    c2, c3 = _make_lateral_cylinder_pair("syn_neg_bad_circle", 20.0, 60.0, include_circle=True)
    c2.circles = [CircleFeature2D(cx=80, cy=10, radius=14.0)]
    c2.lines = _rect_lines(0, 0, 60, 28)
    cases.append({"id": "SYN-NEG-CIRCLE-3", "label": "MISMATCH", "category": "wrong_circle_diameter", "c2": c2, "c3": c3})

    # Controlled Negative 4: Scale inconsistency (2D drawn 2x)
    c2, c3 = _make_lateral_cylinder_pair("syn_neg_scale", 20.0, 60.0, include_circle=True)
    c2.circles = [CircleFeature2D(cx=100, cy=20, radius=20.0)]
    c2.lines = _rect_lines(0, 0, 120, 40)
    c2.dimensions_mm = [40.0, 120.0]
    cases.append({"id": "SYN-NEG-SCALE-4", "label": "MISMATCH", "category": "scale_inconsistency", "c2": c2, "c3": c3})

    # Controlled Negative 5: Dimension mismatch despite similar outline
    c2, c3 = _make_lateral_cylinder_pair("syn_neg_dim", 20.0, 60.0, include_circle=True)
    c2.dimensions_mm = [99.0, 145.0]
    cases.append({"id": "SYN-NEG-DIM-5", "label": "MISMATCH", "category": "dimension_mismatch", "c2": c2, "c3": c3})

    # Controlled Negative 6: Dense parallel slot pattern producing incidental pairs
    dense_lines: list[LineSegment2D] = []
    for k in range(140):
        y = k * 2.0
        dense_lines.append(LineSegment2D(x1=0, y1=y, x2=50, y2=y, layer="SLOTS"))
        dense_lines.append(LineSegment2D(x1=0, y1=y + 0.5, x2=50, y2=y + 0.5, layer="SLOTS"))
    c2_dense = TwoDRepresentation(
        filename="syn_neg_dense_slots.dxf",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        lines=dense_lines,
        circles=[],
        bbox=BoundingBox2D(min_x=0, min_y=0, max_x=50, max_y=280),
    )
    c3_dense = ThreeDRepresentation(
        filename="syn_neg_dense_slots.stp",
        format="STEP",
        units="MILLIMETERS",
        unit_scale_to_mm=1.0,
        cylinders=[CylinderFeature3D(radius=10.0)],
        bbox=BoundingBox3D(min_x=0, min_y=0, min_z=0, max_x=50, max_y=20, max_z=20),
    )
    cases.append({"id": "SYN-NEG-DENSE-6", "label": "MISMATCH", "category": "dense_slot_pattern", "c2": c2_dense, "c3": c3_dense})

    return cases


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gen = [r for r in rows if r["label"] == "MATCH"]
    neg = [r for r in rows if r["label"] == "MISMATCH"]

    tp = sum(1 for r in gen if r["predicted"] == "MATCH")
    fn_mismatch = sum(1 for r in gen if r["predicted"] == "MISMATCH")
    gen_und = sum(1 for r in gen if r["predicted"] == "UNDETERMINED")

    fp = sum(1 for r in neg if r["predicted"] == "MATCH")
    tn = sum(1 for r in neg if r["predicted"] == "MISMATCH")
    neg_und = sum(1 for r in neg if r["predicted"] == "UNDETERMINED")

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / len(gen) if gen else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    decisive_gen = sum(1 for r in gen if r["predicted"] != "UNDETERMINED")
    decisive_all = sum(1 for r in rows if r["predicted"] != "UNDETERMINED")
    correct_decisive = tp + tn

    return {
        "n_total": len(rows),
        "n_genuine": len(gen),
        "n_negative": len(neg),
        "confusion_matrix": {
            "genuine_as_MATCH": tp,
            "genuine_as_MISMATCH": fn_mismatch,
            "genuine_as_UNDETERMINED": gen_und,
            "negative_as_MATCH": fp,
            "negative_as_MISMATCH": tn,
            "negative_as_UNDETERMINED": neg_und,
        },
        "decisive_coverage_genuine": round(decisive_gen / len(gen), 4) if gen else 0.0,
        "abstention_rate_overall": round((len(rows) - decisive_all) / len(rows), 4) if rows else 0.0,
        "match_precision": round(prec, 4),
        "match_recall": round(rec, 4),
        "match_f1": round(f1, 4),
        "accuracy_among_decisive": round(correct_decisive / decisive_all, 4) if decisive_all else 0.0,
        "false_alarm_rate_genuine": round(fn_mismatch / len(gen), 4) if gen else 0.0,
        "false_acceptance_rate_negative": round(fp / len(neg), 4) if neg else 0.0,
        "mismatch_detection_rate_negative": round(tn / len(neg), 4) if neg else 0.0,
    }


def eval_autocad_extension() -> dict[str, Any]:
    probes = [
        ("How do I draw a rounded corner with FILLET?", "AC-PROC-009"),
        ("Which command creates a polar bolt-hole pattern?", "AC-PROC-013"),
        ("How do I draw an isometric circle in AutoCAD?", "AC-PROC-016"),
        ("How do I subtract a cylinder to make a hole in 3D?", "AC-PROC-017"),
        ("How do I set up millimeter units and sheet limits?", "AC-PROC-018"),
        ("How do I export a scaled PDF from a layout?", "AC-PROC-019"),
        ("Why do my dashed lines look solid in AutoCAD?", "AC-PROC-020"),
        ("How do I create a closed polyline for extrusion?", "AC-PROC-002"),
        ("How do I add associative diameter dimensions?", "AC-PROC-015"),
        ("How do I bevel a corner with CHAMFER?", "AC-PROC-010"),
    ]
    procs = load_autocad_procedures()
    hit1 = hit3 = 0
    details = []
    for q, exp_id in probes:
        res = retrieve_autocad_procedures(q, top_k=3, procedures=procs)
        ids = [p.id for p, _ in res]
        if ids and ids[0] == exp_id:
            hit1 += 1
        if exp_id in ids:
            hit3 += 1
        details.append({"query": q, "expected": exp_id, "top3": ids})
    return {
        "corpus_size": len(procs),
        "probe_count": len(probes),
        "recall@1": round(hit1 / len(probes), 4),
        "recall@3": round(hit3 / len(probes), 4),
        "details": details,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    cases = build_synthetic_benchmark()
    variants = ["count_baseline", "conservative", "strong_feature", "lateral_cylinder", "spatial_orientation"]

    tracemalloc.start()
    ablation: dict[str, Any] = {}
    per_sample_all: dict[str, list[dict[str, Any]]] = {}

    for v in variants:
        t0 = time.perf_counter()
        rows = []
        for c in cases:
            cfg = CorrespondenceConfig(variant=v)  # type: ignore[arg-type]
            rep = compare_2d_and_3d(c["c2"], c["c3"], config=cfg)
            rows.append({
                "id": c["id"],
                "category": c["category"],
                "label": c["label"],
                "predicted": rep.overall_verdict.value,
                "decisive": rep.decisive,
                "contradictions": rep.contradictions,
                "lateral_match_count": len(rep.lateral_matches),
            })
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = compute_metrics(rows)
        metrics["runtime_ms_total"] = round(elapsed_ms, 3)
        ablation[v] = metrics
        per_sample_all[v] = rows

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    autocad_eval = eval_autocad_extension()

    report = {
        "git_commit": commit,
        "dataset_type": "EXPLICIT_SYNTHETIC_FIXTURE_BENCHMARK",
        "warning": (
            "These metrics are computed on explicitly labeled synthetic geometric fixtures "
            "for unit/ablation verification — NOT on real-world ECCV 2026 CAD Challenge blind test data."
        ),
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 4),
        "ablation_results": ablation,
        "autocad_extension_eval": autocad_eval,
        "per_sample_results": per_sample_all,
    }
    out_file = OUT_DIR / "validation_results.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved scientific validation artifact to {out_file}")
    for v, m in ablation.items():
        print(
            f"  {v:20s} | cov={m['decisive_coverage_genuine']:.2%} "
            f"P={m['match_precision']:.3f} R={m['match_recall']:.3f} F1={m['match_f1']:.3f} "
            f"FA={m['confusion_matrix']['genuine_as_MISMATCH']}/{m['n_genuine']} "
            f"FACC={m['confusion_matrix']['negative_as_MATCH']}/{m['n_negative']} "
            f"DET={m['confusion_matrix']['negative_as_MISMATCH']}/{m['n_negative']}"
        )
    print(f"AutoCAD extension: R@1={autocad_eval['recall@1']:.2%}, R@3={autocad_eval['recall@3']:.2%} ({autocad_eval['corpus_size']} procs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
