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

## 3. Native Process RAM Profile (Windows OS `WorkingSet64` / `PeakWorkingSet64`)

Measured directly via `Get-Process` (includes native C++/PyTorch allocations, not just Python `tracemalloc`):

| Process Stage | Working Set (MB) | Peak Working Set (MB) |
|---|---:|---:|
| Base Python 3.12 process | 12.4 | 12.4 |
| + `AIService` (Hybrid Precision + `all-MiniLM-L6-v2`, **no CrossEncoder**) | **496.6** | **496.6** |
| + CAD libs (`ezdxf`, `trimesh`, `pymupdf`) | **548.7** | **548.7** |

- **Live Gemini latency (verified end-to-end against `.env`):**
  - `AIService` cold init (Hybrid Precision default): **3,444.9 ms**
  - Live Gemini text RAG smoke test: **42,897.5 ms** (`status=ok`, `source=live_rag`)
  - Live Gemini multimodal vision smoke test (PNG): **34,197.6 ms** (`OK`)
- **Synthetic correspondence engine only (`tracemalloc`):** `0.091 MB`, `< 12 ms` for 16 pairs.
- **Deployment implication:** Even **without** CrossEncoder, Hybrid Precision + CAD libraries reach **548.7 MB RSS**, exceeding a 512 MiB cloud container. Use ≥ 2 GiB RAM or split CAD/API from transformer inference.
