# EG Agent: A Hybrid Neuro-Symbolic and CAD-Aware Agent for Engineering Graphics Problem Solving

**Author / Project:** Engineering Graphics AI Research Prototype (`EG Agent v4.0`)  
**Repository:** `https://github.com/atharvpatil77/engineering-graphics`

## Abstract
EG Agent is a hybrid neuro-symbolic research prototype designed for undergraduate Engineering Graphics education. Rather than relying solely on unconstrained large language model (LLM) generation, EG Agent orchestrates (i) a 141-unit curriculum-aligned Engineering Graphics knowledge corpus and an 80-procedure AutoCAD extension, (ii) a 9-family deterministic analytical solver library generating layered, step-indexed SVG/PNG/PDF/DXF drawings, (iii) a local CPU OCR engine (`rapidocr-onnxruntime`) enabling offline screenshot-to-solver execution, (iv) an OpenCASCADE (`cadquery-ocp 8.0.1.2.0`) B-Rep geometry kernel with hidden-line removal (HLR) orthographic projection, and (v) grounded Gemini multimodal explanation. On the original 98-question retrieval benchmark, Hybrid Precision Retrieval achieves `R@5 = 1.0000` (`MRR = 0.9442`) at `28.47 ms/query`, outperforming CrossEncoder reranking (`658.19 ms/query`). On real ECCV 2026 CAD Challenge training models (`test_fresh`, 16 pairs), OpenCASCADE parses `16/16` valid solids (`422` features recognized, `293.27 ms` average), while general multi-feature scale consensus reduces genuine false alarms from `16/16` to `0/16` (`F1 = 0.914`) with a documented scale-invariance trade-off on uniform-scale negatives.

## 1. Introduction & Problem Statement
General-purpose LLMs frequently hallucinate trigonometric calculations, trace orientations, and CAD dimensions when solving Engineering Graphics problems. EG Agent addresses this by enforcing **deterministic tool precedence**: verifiable calculations, B-Rep measurements, and vector drawings are computed by symbolic/numerical Python modules and OpenCASCADE, while Gemini is used for natural-language synthesis, visual understanding, and pedagogical explanation.

## 2. System Architecture
1. **Knowledge & Retrieval Layer:** 141 audited knowledge units (`S3-B` IIT Guwahati ME111 lectures + `ND_BHATT` extensions), 80 Autodesk-referenced AutoCAD procedures, `all-MiniLM-L6-v2` 384-d embeddings with SHA-256 corpus integrity validation, and HP/VP orientation precision signals.
2. **Deterministic Solver Library (9 Families):** Points, straight lines (dual HT/VT orientations), planes, solids, sections of solids (45° hatching), development of surfaces (parallel-line & radial-line), engineering curves (ellipse, parabola, hyperbola, cycloid, involute, epicycloid, hypocycloid, Archimedean & logarithmic spirals), engineering scales, and isometric scale.
3. **Drawing Engine:** Layered `DrawingScene` primitive IR exporting step-tagged **SVG** (with interactive browser playback), high-res **PNG**, vector **PDF**, and editable AutoCAD R2010 **DXF**.
4. **Multimodal & Local OCR Layer:** PNG/JPG/WEBP/PDF validation (magic bytes, size limits), PyMuPDF page rendering, `rapidocr-onnxruntime` CPU OCR fallback, and inline Gemini vision reasoning.
5. **CAD & Correspondence Layer:** `cadquery-ocp 8.0.1.2.0` exact B-Rep analysis (`Bnd_Box`, `VolumeProperties_s`, `SurfaceProperties_s`, `BRepCheck_Analyzer`), `HLRBRep_Algo` orthographic SVG projection, non-destructive `trimesh` STL diagnostics, `ezdxf` CRLF-safe DXF parsing, manufacturing feature candidate recognition, and 4-axis spatial correspondence (`shape`, `dimensional`, `orientation`, `topological`).
6. **Web Interface:** FastAPI backend + CAD-styled workstation (`/chat`), interactive Three.js 3D & HLR projection inspector (`/viewer`), and architecture view (`/architecture`).

## 3. Experimental Methodology & Measured Results
- **98-Question RAG Benchmark (141 KUs):**
  - Lexical baseline: `R@1=0.6633, R@3=0.8571, R@5=0.9082, MRR=0.7622, nDCG@5=0.7886` (`8.70 ms/q`)
  - Dense (`all-MiniLM-L6-v2`): `R@1=0.8367, R@3=0.9694, R@5=0.9796, MRR=0.8971, nDCG@5=0.9181` (`22.89 ms/q`)
  - **Hybrid + Precision Signals (production default):** `R@1=0.9082, R@3=0.9898, R@5=1.0000, MRR=0.9442, nDCG@5=0.9583` (`28.47 ms/q`)
  - Hybrid + CrossEncoder (`ms-marco-MiniLM-L-6-v2`): `R@1=0.8980, R@3=0.9796, R@5=0.9898, MRR=0.9374, nDCG@5=0.9478` (`658.19 ms/q` — honest negative result on CPU)
- **ECCV 2026 CAD Challenge Pilot (`a2192fa8d0f24c76429f6b07804099dc01b1a292`, 40 pairs: 8 `dev`, 16 `test_legacy`, 16 `test_fresh`):**
  - Zero cross-split SHA-256 leakage.
  - OpenCASCADE exact B-Rep on `test_fresh`: `16/16` valid solids, `422` recognized features, `293.27 ms` mean.
  - Mean normalized bidirectional Chamfer distance (HLR views vs DXF): `0.0922`.
  - Unscaled 1:1 baseline (`test_fresh`): `FA=16/16, F1=0.000` (normalized STEP vs paper-space A4 DXF).
  - General multi-feature scale consensus (`test_fresh`): `cov=100.0%, P=0.842, R=1.000, F1=0.914, FA=0/16, FACC=3/8, DET=1/8`.
- **180-Problem Analytical Solver Benchmark:** See `data/evaluation/scientific_validation/v4_solver_180_benchmark.json` and `docs/solver_validation_report.md`.
- **Process Memory (Windows native `WorkingSet64`):** `AIService` + CAD libraries = `548.7 MB` RSS (exceeds 512 MiB free-tier cloud containers; requires ≥ 2 GiB RAM for full monolithic hosting).

## 4. Limitations & Threats to Validity
1. Analytical solvers cover canonical undergraduate problem templates rather than arbitrary free-form phrasing.
2. Uniform scaling perturbations in unannotated drawings are mathematically indistinguishable from genuine rescaled views; dimensional equivalence requires independent physical dimensions.
3. Native DWG geometry remains unsupported (header-only detection with DXF conversion guidance).
4. Drawing verification provides educational BIS SP 46-referenced rule checks, not formal industrial standards certification.
5. Independent expert human annotation of ECCV geometric features remains future work.

## 5. Future Research
Parametric engineering drawing generation, text-to-CAD synthesis, automated drawing correction, and a domain-specialized small language model fine-tuned on verified paired CAD/drawing supervision.

## 6. Conclusion
EG Agent v4.0 demonstrates that combining Hybrid Precision RAG, deterministic analytical solvers, local CPU OCR, and an OpenCASCADE B-Rep/HLR kernel delivers verifiable, reproducible Engineering Graphics assistance while transparently flagging mathematical ambiguities and system limits.
