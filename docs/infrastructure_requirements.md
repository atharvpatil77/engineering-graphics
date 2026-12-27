# EG-AI v2.1 Infrastructure Requirements & Deployment Cost Report

> **Note:** No paid infrastructure has been purchased. All RAM, latency, and storage numbers below are **directly measured** on Windows Python 3.12.10 CPU hardware unless explicitly marked as estimates.

---

## 1. Measured Memory (RAM) Usage

Measured via Windows native `Get-Process WorkingSet64` / `PeakWorkingSet64` (includes native C++/PyTorch/OpenCASCADE allocations, not just Python `tracemalloc`):

| Process Configuration | Working Set (MB) | Peak Working Set (MB) | Fits 512 MiB Render Free? |
|---|---:|---:|:---:|
| Base Python 3.12 process | 12.4 | 12.4 | Yes |
| Standalone OpenCASCADE (`cadquery-ocp 8.0.1.2.0`) B-Rep + HLR + tessellation | 237.2 | 238.2 | Yes |
| `AIService` (Hybrid Precision + `all-MiniLM-L6-v2`, **no CrossEncoder**) | **496.6** | **496.6** | Marginal / **OOM risk** |
| `AIService` + CAD libraries (`ezdxf`, `trimesh`, `pymupdf`) | **548.7** | **548.7** | **NO (Exceeds 512 MiB)** |
| Full stack with CrossEncoder (`ms-marco-MiniLM-L-6-v2`) added | > 700–900 (est.) | > 900 (est.) | **NO** |

### Why the Render 512 MiB Free Tier Fails
1. Render's free web service enforces a **hard 512 MiB RAM cap**.
2. Even **with CrossEncoder disabled**, loading `torch` + `sentence-transformers` (`all-MiniLM-L6-v2`) reaches **496.6 MB RSS**, leaving only **~15 MB** of headroom before importing `ezdxf`, `trimesh`, `pymupdf`, or `OCP`.
3. Importing the CAD libraries pushes RSS to **548.7 MB** before handling a single concurrent file upload, PDF render, or STEP B-Rep parse — immediately triggering Linux OOM kills (`exit code 137` / `Ran out of memory`).
4. Adding `cadquery-ocp` inside the same worker pushes combined memory further beyond 512 MiB.

---

## 2. Measured Disk Storage & Dependency Sizes

| Component | Measured Size (MB) | Notes |
|---|---:|---|
| `.venv` total | **1,639.3** | Includes PyTorch, VTK, OCP, scipy, transformers, pymupdf |
| Hugging Face model cache (`~/.cache/huggingface`) | **177.1** | `all-MiniLM-L6-v2` + `ms-marco-MiniLM-L-6-v2` |
| `data/` total (local workstation) | **93.6** | Includes ignored raw sources & ECCV pilot |
| `data/raw/` (incl. IITG PDFs + ECCV 40-pair pilot) | **43.9** | ECCV pilot = **10.5 MB** |
| `data/sources/` (N.D. Bhatt PDF, ignored in Git) | **32.4** | Restored from backup zip |
| `data/embeddings/` (141-KU numpy index) | **0.4** | Lightweight production index |
| `data/knowledge/` (141 KUs JSONL) | **0.2** | Pure text |
| `src/` + `app/` + `templates/` + `static/` | **0.9** | Tiny application codebase |

### Top `.venv\Lib\site-packages` Breakdown

| Package | Size (MB) |
|---|---:|
| `torch` | 501.6 |
| `vtk.libs` (pulled by `cadquery-ocp`) | 264.3 |
| `scipy` | 109.2 |
| `transformers` | 101.8 |
| `OCP` | 99.4 |
| `sympy` | 65.9 |
| `cadquery_ocp.libs` | 65.3 |
| `pymupdf` | 52.9 |
| `vtkmodules` | 48.5 |
| `sklearn` | 40.6 |
| `numpy` | 31.1 |
| `matplotlib` | 30.5 |

**Recommended minimum container disk / ephemeral storage:** **5–10 GB** (comfortable headroom for image layers, model cache, and temporary upload cleanup).

---

## 3. Measured CPU Latency & Concurrency Profile

| Operation | Measured Latency | CPU / Memory Impact |
|---|---:|---|
| `AIService` cold init (Hybrid Precision) | 3,444.9 ms | One-time model load |
| Hybrid Precision Retrieval (98-Q mean) | **28.47 ms/q** | Lightweight CPU (default) |
| CrossEncoder Reranking (98-Q mean) | 658.19 ms/q | Heavy CPU (23× slower; optional) |
| DXF Parse (`ezdxf`, 24 real files mean) | 151.07 ms | Moderate CPU |
| STEP Pure-Python Indexer (24 files mean) | 43.79 ms | Very light CPU |
| OpenCASCADE B-Rep Parse (`test_fresh` 16 mean) | 293.27 ms | Moderate CPU (cached via SHA-256) |
| OpenCASCADE HLR Orthographic SVG (`000000.step`) | 85.5 ms | Moderate CPU |
| OpenCASCADE Preview Mesh (`000000.step`) | 182.0 ms | Moderate CPU |
| Live Gemini Text RAG call | ~3–43 s (network/API) | I/O bound (offloaded via threadpool) |
| Live Gemini Multimodal PNG call | ~5–34 s (network/API) | I/O bound (offloaded via threadpool) |

### Expected Concurrent Users (Estimates)
- **Single 1 vCPU / 2 GiB RAM worker:** ~1–3 simultaneous CAD/HLR uploads, ~10–25 concurrent chat users (since Gemini calls are I/O-bound via `run_in_threadpool`).
- **2 vCPU / 4 GiB RAM (recommended small production):** ~4–8 simultaneous CAD/B-Rep jobs, ~30–60 concurrent chat users.
- **Note:** Keep `EGAI_ENABLE_RERANKER=false` (default) to preserve both CPU headroom and `R@5 = 100%` quality.

---

## 4. Recommended Deployment Architectures

1. **Option A — Local Windows Workstation / College Lab Demo (Free, \$0/mo)**
   - Run `.\start_egai.ps1` on any 8 GB RAM laptop. Full OpenCASCADE B-Rep, HLR projections, Three.js viewer, Hybrid Precision RAG, and live Gemini API.
2. **Option B — Single-Container Cloud Deployment (Recommended Production)**
   - **Spec:** **2 vCPU, 2–4 GiB RAM, 10 GB disk** (e.g., Render Standard 2 GiB/4 GiB, Railway Hobby/Pro, Fly.io `shared-cpu-2x` 2–4 GB, or AWS/GCP small VM).
   - **Estimated hosting cost:** **~\$15–\$35 / month** (approximate, check provider's current pricing before purchasing).
   - Keeps deployment simple (single FastAPI service with SHA-256 CAD cache).
3. **Option C — Split Architecture (If forced onto 512 MiB web frontend)**
   - Web/API + deterministic DXF/STEP-fallback + Gemini client on a lightweight 512 MiB container (**\$0–\$7/mo**), paired with a separate 2 GiB worker service hosting OpenCASCADE B-Rep/HLR + `sentence-transformers`. Adds operational complexity.

---

## 5. Estimated Gemini API Expenses

Approximate usage-based estimate (actual billing depends on Google's current per-token pricing for the configured `EGAI_LLM_MODEL` and whether you use the free tier):

| Usage Scenario | Monthly Queries | Est. Monthly API Cost |
|---|---:|---:|
| Free-tier / Student prototype | ≤ 500 text + 100 image | **\$0** (within typical free-tier quotas, subject to rate limits) |
| Light classroom demo (30 students) | ~2,000 text + 500 image | **~\$1–\$5 / mo** (est., Flash-tier model) |
| Active campus deployment | ~20,000 text + 5,000 image | **~\$10–\$30 / mo** (est., Flash-tier model) |

*Always set billing alerts and budget caps in Google AI Studio / Cloud Console before exposing a public endpoint.*
