# EG Agent v3.0 Capability Audit

Audited against repository commit `9fc35d4` (`v3.0-engineering-intelligence`).

| Area | Status in v3.0 | Verified Gap / Upgrade Target for v4.0 |
|---|---|---|
| **9-Family Solver Library** | PARTIAL | Points, lines (dual HT/VT), planes, solids, sections (ellipse hatch), development (cone/cylinder), curves (ellipse/cycloid/involute), scales (RF), isometric scale implemented; **missing** parabola, hyperbola, epicycloid, hypocycloid, Archimedean & logarithmic spirals, and truncated cone/cylinder development |
| **Drawing Generation Engine** | VERIFIED | Layered step-indexed `DrawingScene` exports real SVG, PNG, PDF, DXF with `data-step` playback |
| **Screenshot-to-Solution (Local OCR)** | MISSING | `/api/image_chat` required live Gemini vision; **no local CPU OCR fallback** existed when Gemini quota was exhausted |
| **Agent Orchestration** | VERIFIED | `run_eg_agent()` enforces deterministic solver precedence, bounded execution trace, truthful badges (`VERIFIED SOLVER`, `RETRIEVAL GROUNDED`, `UNDETERMINED`, `PROVIDER ERROR`) |
| **OpenCASCADE 8.0 B-Rep & HLR** | VERIFIED | `16/16` valid real ECCV solids, `422` features recognized, HLR projection SVG, Three.js `/viewer` |
| **4-Axis Drawing–CAD Correspondence** | VERIFIED (with honest trade-off) | Eliminated genuine false alarms (`0/16` on `test_fresh`), but uniform scaling negatives remain mathematically unidentifiable without explicit dimensions (`FACC=3/8`) |
| **Scientific Solver Benchmark** | PARTIAL | Unit tests covered 9 families, but no large **≥ 180-problem** independent analytical benchmark artifact existed |
| **Academic Manuscript & Professor Guide** | MISSING | Needed consolidated `docs/research_manuscript.md`, `docs/professor_demonstration_guide.md`, and `docs/final_project_report.md` |
| **DWG Native Geometry** | UNSUPPORTED | Header-only detection + DXF export guidance (no legitimate bundled DWG kernel) |
