# EG Agent v3.0 — Complete Engineering Intelligence Architecture

**Product:** EG Agent v3.0  
**Tagline:** *Understand. Analyze. Guide.*

## 1. Layered Architecture

```text
User Query / Screenshot / PDF / DXF / STEP / STL / IGES
                        │
                        ▼
      FastAPI Gateway (/api/chat, /api/v3/agent, /api/image_chat, /api/cad/*)
                        │
                        ▼
      Tool-Driven Agent Orchestrator (src/engineering_graphics_ai/agent/)
        ├── Step 1: 9-Family Deterministic Solver Library (solver/library.py)
        │     └── Unified DrawingScene (drawing/engine.py) → SVG / PNG / PDF / DXF
        ├── Step 2: OpenCASCADE 8.0 B-Rep & HLR Engine (cad/backend.py, projection.py)
        │     └── Manufacturing Features (features.py) & 4-Axis Spatial Correspondence
        ├── Step 3: 80-Procedure AutoCAD Extension (knowledge_autocad.py)
        └── Step 4: Hybrid Precision RAG (141 KUs, 28.47 ms/q) + Gemini (quota-safe)
                        │
                        ▼
      Truthful Classification Badge + Expandable Tool Execution Report + Downloads
```

## 2. Release Summary & Honest Limitations
- **9 deterministic solver families:** points, straight lines (dual HT/VT orientations), planes, solids, sections (45° hatching), development of surfaces (parallel/radial), engineering curves (cycloid, involute, ellipse), scales (RF/plain/diagonal/Vernier/isometric), and isometric scale.
- **Multi-format vector/raster exports:** Interactive step-playback **SVG**, high-res **PNG**, vector **PDF**, and editable AutoCAD R2010 **DXF** via `/api/v3/exports/{export_id}/{fmt}`.
- **Exact CAD backend:** `cadquery-ocp 8.0.1.2.0` (`16/16` valid real ECCV B-Rep solids, `422` features recognized, HLR orthographic SVG projection, Three.js `/viewer`).
- **Gemini resilience:** HTTP 429 daily quota exhaustion fails fast without wasting retries; deterministic solvers, CAD, and retrieval stay operational offline.
- **Honest limitations:** Analytical solvers cover standard canonical undergraduate problem templates rather than arbitrary free-form word problems; DWG remains header-only detection; drawing verification is educational rather than formal BIS/ISO certification; production hosting needs ≥ 2 GiB RAM (512 MiB Render free tier OOMs at 548.7 MB RSS).
