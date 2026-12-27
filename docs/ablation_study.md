# EG-AI Ablation Study

## 1. RAG Retrieval Ablation (Original 98-Question Benchmark, 141 KUs)

Measured directly on `data/evaluation/gold_questions_98.jsonl` via `scripts/run_real_world_benchmarks.py` (artifact: `data/evaluation/scientific_validation/real_world_benchmarks.json`):

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Mean Latency (ms/q) |
|---|---:|---:|---:|---:|---:|---:|
| Lexical overlap baseline | 0.6633 | 0.8571 | 0.9082 | 0.7622 | 0.7886 | 8.70 |
| Dense (`all-MiniLM-L6-v2`) | 0.8367 | 0.9694 | 0.9796 | 0.8971 | 0.9181 | 22.89 |
| **Hybrid + HP/VP Precision Signals** | **0.9082** | **0.9898** | **1.0000** | **0.9442** | **0.9583** | **28.47** |
| Hybrid + CrossEncoder Reranker | 0.8980 | 0.9796 | 0.9898 | 0.9374 | 0.9478 | 658.19 |

**Key scientific finding (honest negative result for CrossEncoder on CPU):**
- Moving from lexical → dense → hybrid+precision produced clear monotonic gains (`+0.2449` R@1, `+0.0918` R@5, `+0.1820` MRR, `+0.1697` nDCG@5) at only `28.47 ms/q`.
- Adding `ms-marco-MiniLM-L-6-v2` CrossEncoder reranking added **+629.7 ms/q (23× slower on CPU)** while slightly *lowering* R@1 (`-0.0102`), R@5 (`-0.0102`), and MRR (`-0.0068`) relative to `hybrid_precision` alone.

## 2. AutoCAD Procedural Extension (20 Procedures, 10 Probes)
- Lexical/command-aware retriever: **Recall@1 = 0.7000, Recall@3 = 1.0000**.

## 3. Cross-Modal Correspondence Ablation (Synthetic Controlled Suite: 10 Genuine + 6 Negatives)

Artifact: `data/evaluation/scientific_validation/validation_results.json` (explicitly labeled synthetic fixtures):

| Variant | Decisive Cov (Gen) | Precision | Recall | F1 | FA (Gen) | FACC (Neg) | DET (Neg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `count_baseline` | 100.00% | 0.556 | 0.500 | 0.526 | 5/10 | 4/6 | 2/6 |
| `conservative` (Phase 7 pattern) | 0.00% | 0.000 | 0.000 | 0.000 | 0/10 | 0/6 | 5/6 |
| `strong_feature` (Phase 8 pattern) | 50.00% | 1.000 | 0.500 | 0.667 | 0/10 | 0/6 | 5/6 |
| `lateral_cylinder` (Phase 9 pattern) | 100.00% | 0.909 | 1.000 | 0.952 | 0/10 | 1/6 | 5/6 |
| `spatial_orientation` (final) | **100.00%** | **1.000** | **1.000** | **1.000** | **0/10** | **0/6** | **6/6** |

*Comparison with historical checkpoints (reference figures only, different underlying datasets):*
- Historical Phase 7 (`52903e3`): cov `0%`, FA `0/16`, FACC `0/8`, DET `3/8`.
- Historical Phase 8 (`40108f6`/`b5bb05c`): cov `50%`, P `8/8`, R `8/16`, F1 `0.6667`, FA `0/16`, FACC `0/8`.
- Historical Phase 9 (`74a0b61`): cov `81.25%`, P `13/13`, R `13/16`, F1 `0.8966`, FA `0/16`, FACC `0/8`, DET `3/8`.

## 4. Real-World ECCV 2026 CAD Challenge Pilot (`test_fresh`: 16 Genuine + 8 Controlled Negatives)

Raw, **unscaled** 1:1 metric evaluation (no dataset-specific scale hack applied):

| Variant | Decisive Cov (Gen) | Precision | Recall | F1 | FA (Gen) | FACC (Neg) | DET (Neg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `count_baseline` | 87.50% | 0.000 | 0.000 | 0.000 | 14/16 | 0/8 | 7/8 |
| `conservative` | 87.50% | 0.000 | 0.000 | 0.000 | 14/16 | 0/8 | 6/8 |
| `strong_feature` | 87.50% | 0.000 | 0.000 | 0.000 | 14/16 | 0/8 | 6/8 |
| `lateral_cylinder` | 87.50% | 0.000 | 0.000 | 0.000 | 14/16 | 0/8 | 7/8 |
| `spatial_orientation` | 87.50% | 0.000 | 0.000 | 0.000 | 14/16 | 0/8 | 7/8 |

**Root cause:** See `docs/error_analysis.md` — `train/target_step` models are normalized to ~unit bounding volume (`[-1, 1]`), while `train/techdraw/dxf` exports use paper-space sheet coordinates (~205×162 mm). Without declared drawing viewport scale metadata, strict 1:1 physical comparison correctly refuses to match different absolute diameters.
