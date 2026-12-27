# EG-AI Performance Report (CPU-Only Laptop)

Measured on Windows, Python 3.12.10, CPU execution via `scripts/run_real_world_benchmarks.py` (`data/evaluation/scientific_validation/real_world_benchmarks.json`).

## 1. Retrieval Latency (98 Questions, 141 KUs)

| Stage | Mean Latency (ms/q) | Relative to Lexical |
|---|---:|---:|
| Lexical overlap baseline | 8.70 | 1.0× |
| Dense vector (`all-MiniLM-L6-v2`) | 22.89 | 2.6× |
| Hybrid + HP/VP Precision Signals | 28.47 | 3.3× |
| Hybrid + CrossEncoder (`ms-marco-MiniLM-L-6-v2`) | 658.19 | **75.7×** |

## 2. CAD Parsing Latency (24 Real ECCV 2026 Files)

| Parser | Success Rate | Mean Time (ms/file) |
|---|---:|---:|
| 2D DXF (`ezdxf`) | 24/24 (100%) | 151.07 |
| 3D STEP (pure-Python ISO 10303-21) | 24/24 (100%) | 43.79 |

## 3. Memory Profile & Optimization Applied
- **Thread-safe model caching:** Added module-level `_MODEL_CACHE` + `threading.Lock` in `src/engineering_graphics_ai/retrieval/reranker.py` to prevent repeated transformer weight reloads.
- **Peak Python traced memory during full benchmark (MiniLM + CrossEncoder + 24 real DXF/STEP):** **410.2 MB** (excluding native PyTorch C++ allocator overhead, which pushes total RSS even higher).
- **Synthetic correspondence engine only:** **0.091 MB** traced memory, `< 12 ms` for 16 pairs.
- **Deployment implication:** A 512 MiB RAM container (e.g., Render free tier) **cannot** reliably host PyTorch + `sentence-transformers` + `CrossEncoder` + `ezdxf` + `trimesh`. Use ≥ 2 GiB RAM or split CAD/API from transformer inference.
