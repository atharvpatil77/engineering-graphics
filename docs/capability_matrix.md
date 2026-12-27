# EG-AI Capability Matrix

| # | Capability | Status | Backend / Implementation | Honest Limitations |
|---|---|---|---|---|
| 1 | Engineering Graphics theory & procedures RAG | **VERIFIED** (offline/mock); **BLOCKED** (live Gemini requires API key) | 141-KU corpus, `all-MiniLM-L6-v2`, Hybrid lexical+dense, thread-safe cached `ms-marco-MiniLM-L-6-v2` CrossEncoder | Requires `EGAI_API_KEY`/`GEMINI_API_KEY` for live LLM synthesis |
| 2 | AutoCAD procedural assistant | **VERIFIED** | 20 structured procedures in `data/knowledge_extensions/autocad/procedures.jsonl`, `knowledge_autocad.py` | Kept separate from original 141-KU benchmark; lexical/command retrieval |
| 3 | Drawing & screenshot understanding | **PARTIAL** | `visual/processor.py` (PNG/JPG/WEBP/PDF validation + PyMuPDF rendering) + `GeminiProvider.generate_multimodal` | Live vision reasoning blocked without `EGAI_API_KEY`; metadata & validation verified |
| 4 | Engineering drawing verification | **VERIFIED** | `verification/engine.py` (6 deterministic BIS SP 46-referenced rules + visual uncertainty rule) | Educational rule checks only; not formal standards certification |
| 5 | 2D CAD drawing intelligence | **VERIFIED** (DXF); **UNSUPPORTED** (DWG geometry) | `cad/dxf_analyzer.py` (`ezdxf`), `cad/dwg_detector.py` | DWG is header-only detection with export guidance |
| 6 | 3D CAD model understanding | **PARTIAL** | `cad/step_analyzer.py` (pure-Python ISO 10303-21), `cad/stl_analyzer.py` (`trimesh`), `cad/iges_analyzer.py` | No OpenCASCADE (`OCP`) installed; STEP bbox is `APPROXIMATE_CARTESIAN_EXTREMA`, no volume/area |
| 7 | Cross-modal 2D–3D correspondence | **VERIFIED** (synthetic ablation); **PARTIAL** (pending real ECCV pilot) | `intelligence/correspondence.py` (5 variants: count, conservative, strong_feature, lateral_cylinder, spatial_orientation) | Needs real-world held-out ECCV evaluation before generalization claims |
| 8 | FastAPI web app & APIs | **VERIFIED** | `/api/chat`, `/api/image_chat`, `/api/analyze_dxf`, `/api/analyze_step`, `/api/analyze_model`, `/api/analyze_drawing`, `/api/health` | Sync handlers offloaded via `run_in_threadpool` |
