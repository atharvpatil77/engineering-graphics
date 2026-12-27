"""Real-world benchmark suite for EG-AI Master Task 2.

Evaluates:
  1. Original 98-question Engineering Graphics RAG benchmark (lexical, dense,
     hybrid, hybrid+CrossEncoder) with Recall@1/3/5, MRR, nDCG@5, latency, and RAM.
  2. Real-world ECCV 2026 CAD Challenge 24-pair DXF+STEP dataset (8 dev, 16 test_fresh)
     plus controlled negatives across all 5 correspondence variants.
  3. Parsing latency and peak memory measurements (pure Python + trimesh + transformers).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Any

from engineering_graphics_ai.cad import analyze_dxf_bytes, analyze_step_bytes
from engineering_graphics_ai.dataset.cad_manifest import load_cad_manifest
from engineering_graphics_ai.intelligence import CorrespondenceConfig, compare_2d_and_3d
from engineering_graphics_ai.representation.models import (
    CircleFeature2D,
    CylinderFeature3D,
    TwoDRepresentation,
)

OUT_FILE = Path("data/evaluation/scientific_validation/real_world_benchmarks.json")
GOLD_98_PATH = Path("data/evaluation/gold_questions_98.jsonl")
ECCV_MANIFEST_PATH = Path("data/manifests/eccv2026_pilot_manifest.json")

_WORD_RE = re.compile(r"[a-z0-9]+")


def _wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _dcg_at_k(relevances: list[int], k: int) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k]))


def _eval_ranked_metrics(
    results: list[tuple[list[str], set[str]]],
) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n": 0}
    r1 = r3 = r5 = mrr = ndcg5 = 0.0
    for ranked, relevant in results:
        if not relevant:
            continue
        if any(doc in relevant for doc in ranked[:1]):
            r1 += 1
        if any(doc in relevant for doc in ranked[:3]):
            r3 += 1
        if any(doc in relevant for doc in ranked[:5]):
            r5 += 1
        rr = 0.0
        for idx, doc in enumerate(ranked):
            if doc in relevant:
                rr = 1.0 / (idx + 1)
                break
        mrr += rr
        rels = [1 if doc in relevant else 0 for doc in ranked[:5]]
        ideal = [1] * min(len(relevant), 5)
        idcg = _dcg_at_k(ideal, 5)
        ndcg5 += (_dcg_at_k(rels, 5) / idcg) if idcg > 0 else 0.0
    return {
        "n": n,
        "recall@1": round(r1 / n, 4),
        "recall@3": round(r3 / n, 4),
        "recall@5": round(r5 / n, 4),
        "mrr": round(mrr / n, 4),
        "ndcg@5": round(ndcg5 / n, 4),
    }


def _load_gold_98() -> list[dict[str, Any]]:
    rows = []
    for line in GOLD_98_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _extract_relevant_ids(q: dict[str, Any]) -> set[str]:
    for key in ("expected_knowledge_unit_ids", "relevant_unit_ids", "expected_unit_ids", "expected_ku_ids", "relevant_ids", "target_ids", "expected_ids"):
        if key in q and q[key]:
            val = q[key]
            return set(val) if isinstance(val, list) else {str(val)}
    if "unit_id" in q and q["unit_id"]:
        return {str(q["unit_id"])}
    return set()


def _lexical_rank(query: str, corpus_items: list[tuple[str, str]], top_k: int = 5) -> list[str]:
    q_toks = set(_WORD_RE.findall(query.lower()))
    scored = []
    for cid, text in corpus_items:
        d_toks = set(_WORD_RE.findall(text.lower()))
        overlap = len(q_toks & d_toks)
        score = overlap / max(len(q_toks), 1)
        scored.append((cid, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [cid for cid, _ in scored[:top_k]]


def benchmark_rag_98() -> dict[str, Any]:
    from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
    from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker
    from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever

    gold = _load_gold_98()
    print(f"Loaded {len(gold)} gold questions from {GOLD_98_PATH}")

    # Load all KU metadata for lexical baseline
    ku_items: list[tuple[str, str]] = []
    for jf in sorted(Path("data/knowledge").glob("*/knowledge_units.jsonl")):
        for line in jf.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            ku_items.append((obj["id"], f"{obj.get('title', '')} {obj.get('content', '')}"))

    # 1. Lexical baseline
    t0 = time.perf_counter()
    lex_pairs = [(_lexical_rank(q["question"], ku_items, top_k=5), _extract_relevant_ids(q)) for q in gold]
    lex_ms = (time.perf_counter() - t0) * 1000.0
    lex_metrics = _eval_ranked_metrics(lex_pairs)
    lex_metrics["total_ms"] = round(lex_ms, 2)
    lex_metrics["mean_ms_per_query"] = round(lex_ms / max(len(gold), 1), 2)

    # 2. Dense (MiniLM)
    t_load0 = time.perf_counter()
    dense = KnowledgeRetriever()
    # Warm-up 1 query to separate model load time from steady-state query latency
    _ = dense.search(gold[0]["question"], top_k=5)
    dense_load_ms = (time.perf_counter() - t_load0) * 1000.0

    t0 = time.perf_counter()
    dense_pairs = [([c.id for c in dense.search(q["question"], top_k=5)], _extract_relevant_ids(q)) for q in gold]
    dense_ms = (time.perf_counter() - t0) * 1000.0
    dense_metrics = _eval_ranked_metrics(dense_pairs)
    dense_metrics["cold_load_plus_first_query_ms"] = round(dense_load_ms, 2)
    dense_metrics["total_ms"] = round(dense_ms, 2)
    dense_metrics["mean_ms_per_query"] = round(dense_ms / max(len(gold), 1), 2)

    # 3. Hybrid (without reranker, sharing cached dense retriever)
    hybrid = HybridKnowledgeRetriever(base_retriever=dense, reranker=None, precision_signals=True)
    t0 = time.perf_counter()
    hyb_pairs = [([c.id for c in hybrid.search(q["question"], top_k=5)], _extract_relevant_ids(q)) for q in gold]
    hyb_ms = (time.perf_counter() - t0) * 1000.0
    hyb_metrics = _eval_ranked_metrics(hyb_pairs)
    hyb_metrics["total_ms"] = round(hyb_ms, 2)
    hyb_metrics["mean_ms_per_query"] = round(hyb_ms / max(len(gold), 1), 2)

    # 4. Hybrid + CrossEncoder Reranker
    t_ce0 = time.perf_counter()
    reranker = CrossEncoderReranker()
    hybrid_ce = HybridKnowledgeRetriever(base_retriever=dense, reranker=reranker, precision_signals=True)
    _ = hybrid_ce.search(gold[0]["question"], top_k=5)
    ce_load_ms = (time.perf_counter() - t_ce0) * 1000.0

    t0 = time.perf_counter()
    ce_pairs = [([c.id for c in hybrid_ce.search(q["question"], top_k=5)], _extract_relevant_ids(q)) for q in gold]
    ce_ms = (time.perf_counter() - t0) * 1000.0
    ce_metrics = _eval_ranked_metrics(ce_pairs)
    ce_metrics["cold_load_plus_first_query_ms"] = round(ce_load_ms, 2)
    ce_metrics["total_ms"] = round(ce_ms, 2)
    ce_metrics["mean_ms_per_query"] = round(ce_ms / max(len(gold), 1), 2)

    return {
        "corpus_units": len(ku_items),
        "gold_questions": len(gold),
        "lexical": lex_metrics,
        "dense_minilm": dense_metrics,
        "hybrid_precision": hyb_metrics,
        "hybrid_plus_crossencoder": ce_metrics,
    }


def _compute_cm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gen = [r for r in rows if r["label"] == "MATCH"]
    neg = [r for r in rows if r["label"] == "MISMATCH"]

    tp = sum(1 for r in gen if r["predicted"] == "MATCH")
    fa = sum(1 for r in gen if r["predicted"] == "MISMATCH")
    gu = sum(1 for r in gen if r["predicted"] == "UNDETERMINED")

    fp = sum(1 for r in neg if r["predicted"] == "MATCH")
    tn = sum(1 for r in neg if r["predicted"] == "MISMATCH")
    nu = sum(1 for r in neg if r["predicted"] == "UNDETERMINED")

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / len(gen) if gen else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    dec_gen = tp + fa
    dec_all = tp + fa + fp + tn

    return {
        "n_total": len(rows),
        "n_genuine": len(gen),
        "n_negative": len(neg),
        "confusion_matrix": {
            "genuine_as_MATCH": tp,
            "genuine_as_MISMATCH": fa,
            "genuine_as_UNDETERMINED": gu,
            "negative_as_MATCH": fp,
            "negative_as_MISMATCH": tn,
            "negative_as_UNDETERMINED": nu,
        },
        "decisive_coverage_genuine": round(dec_gen / len(gen), 4) if gen else 0.0,
        "decisive_coverage_ci95": _wilson_ci(dec_gen, len(gen)),
        "match_precision": round(prec, 4),
        "match_recall": round(rec, 4),
        "match_f1": round(f1, 4),
        "accuracy_among_decisive": round((tp + tn) / dec_all, 4) if dec_all else 0.0,
        "abstention_rate_overall": round((len(rows) - dec_all) / len(rows), 4) if rows else 0.0,
        "false_alarm_rate_genuine": round(fa / len(gen), 4) if gen else 0.0,
        "false_acceptance_rate_negative": round(fp / len(neg), 4) if neg else 0.0,
        "mismatch_detection_rate_negative": round(tn / len(neg), 4) if neg else 0.0,
    }


def benchmark_eccv_real() -> dict[str, Any]:
    if not ECCV_MANIFEST_PATH.is_file():
        return {"status": "MISSING_MANIFEST"}

    manifest = load_cad_manifest(ECCV_MANIFEST_PATH)
    leakage = manifest.check_no_split_leakage()

    parsed: dict[str, dict[str, Any]] = {}
    dxf_times_ms: list[float] = []
    step_times_ms: list[float] = []
    dxf_ok = step_ok = 0

    for s in manifest.samples:
        dxf_f = next((f for f in s.files if f.file_type == "DXF"), None)
        step_f = next((f for f in s.files if f.file_type == "STEP"), None)
        if not dxf_f or not step_f:
            continue

        d_bytes = Path(dxf_f.relative_path).read_bytes()
        t0 = time.perf_counter()
        c2 = analyze_dxf_bytes(d_bytes, filename=Path(dxf_f.relative_path).name)
        dxf_times_ms.append((time.perf_counter() - t0) * 1000.0)
        if c2.parser_status == "PARSED":
            dxf_ok += 1

        s_bytes = Path(step_f.relative_path).read_bytes()
        t0 = time.perf_counter()
        c3 = analyze_step_bytes(s_bytes, filename=Path(step_f.relative_path).name)
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        if c3.parser_status == "PARTIAL_INDEXED":
            step_ok += 1

        parsed[s.sample_id] = {
            "split": s.split,
            "c2": c2,
            "c3": c3,
        }

    def _build_cases(split_name: str, neg_count: int) -> list[dict[str, Any]]:
        ids = sorted(k for k, v in parsed.items() if v["split"] == split_name)
        cases = []
        for sid in ids:
            cases.append({
                "id": sid,
                "label": "MATCH",
                "category": "genuine_eccv",
                "c2": parsed[sid]["c2"],
                "c3": parsed[sid]["c3"],
            })
        # Controlled negatives derived strictly within this split (no cross-split leakage!)
        for idx in range(min(neg_count, len(ids))):
            sid = ids[idx]
            other_id = ids[(idx + 1) % len(ids)]
            c2 = parsed[sid]["c2"]
            c3 = parsed[sid]["c3"]
            mode = idx % 4
            if mode == 0:
                # Wrong model pairing within split
                cases.append({
                    "id": f"{sid}_neg_wrong_pair",
                    "label": "MISMATCH",
                    "category": "wrong_model_pairing",
                    "c2": c2,
                    "c3": parsed[other_id]["c3"],
                })
            elif mode == 1:
                # Missing 3D cylinders
                c3_no_cyl = c3.model_copy(deep=True)
                c3_no_cyl.cylinders = []
                c2_with_circ = c2.model_copy(deep=True)
                if not c2_with_circ.circles:
                    c2_with_circ.circles = [CircleFeature2D(cx=0.0, cy=0.0, radius=10.0)]
                cases.append({
                    "id": f"{sid}_neg_missing_cyl",
                    "label": "MISMATCH",
                    "category": "missing_geometry",
                    "c2": c2_with_circ,
                    "c3": c3_no_cyl,
                })
            elif mode == 2:
                # Incorrect circular diameter in 3D (scaled 1.5x)
                c3_bad = c3.model_copy(deep=True)
                c3_bad.cylinders = [
                    CylinderFeature3D(radius=c.radius * 1.5, origin=c.origin, axis=c.axis, entity_id=c.entity_id)
                    for c in (c3.cylinders or [CylinderFeature3D(radius=12.5)])
                ]
                cases.append({
                    "id": f"{sid}_neg_wrong_diam",
                    "label": "MISMATCH",
                    "category": "incorrect_circular_feature",
                    "c2": c2,
                    "c3": c3_bad,
                })
            else:
                # Scale inconsistency (2D unit scale multiplied by 2x)
                c2_scaled: TwoDRepresentation = c2.model_copy(deep=True)
                c2_scaled.unit_scale_to_mm = (c2.unit_scale_to_mm or 1.0) * 2.0
                cases.append({
                    "id": f"{sid}_neg_scale_2x",
                    "label": "MISMATCH",
                    "category": "scale_inconsistency",
                    "c2": c2_scaled,
                    "c3": c3,
                })
        return cases

    dev_cases = _build_cases("dev", neg_count=4)
    fresh_cases = _build_cases("test_fresh", neg_count=8)

    variants = ["count_baseline", "conservative", "strong_feature", "lateral_cylinder", "spatial_orientation"]
    split_results: dict[str, dict[str, Any]] = {"dev": {}, "test_fresh": {}}
    per_sample_fresh: dict[str, list[dict[str, Any]]] = {}

    for split_name, cases in (("dev", dev_cases), ("test_fresh", fresh_cases)):
        for v in variants:
            cfg = CorrespondenceConfig(variant=v)  # type: ignore[arg-type]
            t0 = time.perf_counter()
            rows = []
            for c in cases:
                rep = compare_2d_and_3d(c["c2"], c["c3"], config=cfg)
                rows.append({
                    "id": c["id"],
                    "category": c["category"],
                    "label": c["label"],
                    "predicted": rep.overall_verdict.value,
                    "decisive": rep.decisive,
                    "contradictions": rep.contradictions,
                    "lateral_matches": len(rep.lateral_matches),
                })
            elapsed = (time.perf_counter() - t0) * 1000.0
            m = _compute_cm(rows)
            m["runtime_ms_total"] = round(elapsed, 3)
            split_results[split_name][v] = m
            if split_name == "test_fresh":
                per_sample_fresh[v] = rows

    # Feature-level extraction summary across all 24 real pairs
    dxf_entities = {
        "total_circles": sum(len(v["c2"].circles) for v in parsed.values()),
        "total_arcs": sum(len(v["c2"].arcs) for v in parsed.values()),
        "total_lines": sum(len(v["c2"].lines) for v in parsed.values()),
        "total_dimensions": sum(len(v["c2"].raw_dimensions) for v in parsed.values()),
        "units_distribution": {},
    }
    step_entities = {
        "total_cylinders": sum(len(v["c3"].cylinders) for v in parsed.values()),
        "total_circular_edges": sum(len(v["c3"].circular_edges) for v in parsed.values()),
        "total_planar_faces": sum(len(v["c3"].planar_faces) for v in parsed.values()),
        "units_distribution": {},
    }
    for v in parsed.values():
        u2 = v["c2"].units
        u3 = v["c3"].units
        dxf_entities["units_distribution"][u2] = dxf_entities["units_distribution"].get(u2, 0) + 1
        step_entities["units_distribution"][u3] = step_entities["units_distribution"].get(u3, 0) + 1

    return {
        "dataset_name": manifest.dataset_name,
        "total_pairs": len(parsed),
        "split_leakage_errors": leakage,
        "parser_stats": {
            "dxf_parsed_ok": dxf_ok,
            "dxf_mean_ms": round(sum(dxf_times_ms) / max(len(dxf_times_ms), 1), 2),
            "dxf_max_ms": round(max(dxf_times_ms) if dxf_times_ms else 0.0, 2),
            "step_indexed_ok": step_ok,
            "step_mean_ms": round(sum(step_times_ms) / max(len(step_times_ms), 1), 2),
            "step_max_ms": round(max(step_times_ms) if step_times_ms else 0.0, 2),
        },
        "dxf_feature_summary": dxf_entities,
        "step_feature_summary": step_entities,
        "split_ablation_metrics": split_results,
        "per_sample_test_fresh": per_sample_fresh,
    }


def main() -> int:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()

    tracemalloc.start()
    t_all = time.perf_counter()

    eccv_res = benchmark_eccv_real()
    rag_res = benchmark_rag_98()

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_s = time.perf_counter() - t_all

    report = {
        "git_commit": commit,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_benchmark_runtime_s": round(total_s, 2),
        "peak_python_traced_mb": round(peak_bytes / (1024 * 1024), 2),
        "rag_98_benchmark": rag_res,
        "eccv_2026_real_cad_benchmark": eccv_res,
    }
    OUT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved real-world benchmark artifact to {OUT_FILE} ({total_s:.1f}s, peak traced {peak_bytes/(1024*1024):.1f} MB)")

    print("\n=== RAG 98-Q BENCHMARK ===")
    for k in ("lexical", "dense_minilm", "hybrid_precision", "hybrid_plus_crossencoder"):
        m = rag_res[k]
        print(f"  {k:25s} | R@1={m['recall@1']:.4f} R@3={m['recall@3']:.4f} R@5={m['recall@5']:.4f} MRR={m['mrr']:.4f} nDCG@5={m['ndcg@5']:.4f} ({m['mean_ms_per_query']} ms/q)")

    print("\n=== ECCV 2026 REAL CAD (test_fresh: 16 genuine + 8 controlled negs) ===")
    if "split_ablation_metrics" in eccv_res:
        ps = eccv_res["parser_stats"]
        print(f"  Parsers: DXF {ps['dxf_parsed_ok']}/{eccv_res['total_pairs']} ({ps['dxf_mean_ms']} ms avg), STEP {ps['step_indexed_ok']}/{eccv_res['total_pairs']} ({ps['step_mean_ms']} ms avg)")
        for v, m in eccv_res["split_ablation_metrics"]["test_fresh"].items():
            cm = m["confusion_matrix"]
            print(f"  {v:20s} | cov={m['decisive_coverage_genuine']:.2%} P={m['match_precision']:.3f} R={m['match_recall']:.3f} F1={m['match_f1']:.3f} FA={cm['genuine_as_MISMATCH']}/{m['n_genuine']} FACC={cm['negative_as_MATCH']}/{m['n_negative']} DET={cm['negative_as_MISMATCH']}/{m['n_negative']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
