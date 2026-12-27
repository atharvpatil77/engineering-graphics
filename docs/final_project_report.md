# EG Agent v4.0 — Final Project Report

**Product:** EG Agent — *Understand. Analyze. Guide.*  
**Repository:** `https://github.com/atharvpatil77/engineering-graphics`  
**Release Tag:** `v4.0-research-release`

## Final System Summary
1. **RAG Knowledge Engine:** 141 Engineering Graphics KUs + 80 AutoCAD procedures. Hybrid Precision Retrieval (`R@5 = 1.0000`, `MRR = 0.9442`, `28.47 ms/q` on 98-Q benchmark).
2. **Deterministic Solver Library (9 Families):** Points, straight lines (dual HT/VT orientations), planes, solids, sections (45° hatching), development (parallel/radial), engineering curves (ellipse, parabola, hyperbola, cycloid, involute, epicycloid, hypocycloid, Archimedean & logarithmic spirals), scales, isometric scale. Verified **`180/180`** on independent analytical benchmark (`32.7 ms`).
3. **Unified Drawing Engine:** Step-indexed `DrawingScene` exporting **SVG** (interactive playback), **PNG**, **PDF**, and editable AutoCAD R2010 **DXF** (`INSUNITS=4` mm).
4. **Local CPU OCR (`rapidocr-onnxruntime 1.4.4`):** Offline screenshot-to-solver workflow verified end-to-end (`6.4 s`, confidence `0.959` on rendered cone problem → exact solver + downloadable drawing even without Gemini).
5. **OpenCASCADE 8.0 B-Rep & HLR Kernel (`cadquery-ocp`):** `16/16` valid real ECCV `test_fresh` solids, `422` recognized features, `293.27 ms` mean, exact HLR SVG projections, Three.js `/viewer`, non-destructive `trimesh` STL diagnostics, CRLF-safe `ezdxf` DXF parser.
6. **4-Axis Drawing–CAD Correspondence:** Eliminated real-world ECCV genuine false alarms (`16/16 → 0/16`, `F1 = 0.914` on `test_fresh`) with honest reporting of the uniform-scale trade-off (`FACC = 3/8`).
7. **Infrastructure:** Measured `548.7 MB` RSS (Hybrid Precision + CAD libs) exceeds Render 512 MiB free tier; requires **≥ 2 GiB RAM** (~$15–$35/mo est.) or free local workstation (`.\start_egai.ps1`). No paid infrastructure purchased.
8. **Private Assets Requiring Separate Backup:** `.env`, `data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf`, `data/raw/eccv2026_cad_challenge/`, and `da73217e-fef5-4cf2-baef-0e9005b4a90a.zip` (cloud drive or external USB backup recommended).
