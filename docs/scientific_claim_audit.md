# EG-AI Scientific Claim Audit

| Claim | Status | Basis / Caveat |
|---|---|---|
| "141-KU Engineering Graphics corpus preserved & verified" | **SUPPORTED** | Validated by `corpus_validation_report.json` and SHA-256 index check |
| "Hybrid + precision signals achieves R@5=100%, MRR=0.9442 on 98-Q benchmark" | **SUPPORTED** | Measured directly in `real_world_benchmarks.json` (`28.47 ms/q`) |
| "CrossEncoder improves retrieval quality on the 141-KU corpus" | **REFUTED (this run)** | Measured `R@5=0.9898, MRR=0.9374` at `658.19 ms/q` — slower and slightly lower than `hybrid_precision` |
| "DXF parser extracts entities from real SolidWorks/ECCV DXFs" | **SUPPORTED** | 24/24 real ECCV DXFs parsed after CRLF fix (`72` circles, `307` arcs, `2,552` lines) |
| "STEP indexer extracts exact B-Rep bounding boxes / volume" | **UNSUPPORTED** | Pure-Python indexer reports `APPROXIMATE_CARTESIAN_EXTREMA` and omits volume/area |
| "DWG geometry is parsed natively" | **UNSUPPORTED** | Header-only version detection with honest conversion guidance |
| "Cross-modal correspondence achieves F1=1.00 on synthetic 2D–3D fixtures" | **SUPPORTED (synthetic only)** | Explicitly labeled synthetic fixtures; NOT generalized real-world performance |
| "Cross-modal correspondence generalizes out-of-the-box to unscaled ECCV TechDraw pairs" | **REFUTED (without scale recovery)** | `FA=14/16` due to normalized STEP vs paper-space A4 DXF coordinate mismatch (~55.6× on `000000`) |
| "Drawing verification provides formal BIS SP 46 certification" | **UNSUPPORTED** | Educational rule checks only; not formal industrial certification |
| "Live Gemini vision/text verified in this session" | **BLOCKED** | No `EGAI_API_KEY` / `GEMINI_API_KEY` present in environment |
| "All 288 tests pass; 5 missing backup-zip tests fail honestly" | **SUPPORTED** | `288 passed, 5 failed, 1 warning` (4 `test_nd_bhatt_audit.py` + 1 `S4-B`) |
| "Remote GitHub backup pushed" | **BLOCKED** | Local commit + tag + 40.3 MB bundle complete; remote push blocked by missing cached HTTPS credentials |
