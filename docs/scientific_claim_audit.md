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
| "Cross-modal correspondence generalizes out-of-the-box to unscaled ECCV TechDraw pairs" | **REFUTED (without scale estimation)** | Raw 1:1 metric comparison yielded `FA=14/16` (`test_legacy`), `FA=16/16` (`test_fresh`) due to normalized STEP vs paper-space A4 DXF coordinates |
| "General multi-feature scale consensus eliminates genuine false alarms on unseen ECCV pairs" | **SUPPORTED (with honest trade-off)** | On unseen `test_fresh` (`000024`–`000039`), achieved `F1=0.914, R=1.000, FA=0/16` with NO hard-coded scale, but uniform-scale negatives increased `FACC` to `3/8` (`DET=1/8`) |
| "Drawing verification provides formal BIS SP 46 certification" | **UNSUPPORTED** | Educational rule checks only; not formal industrial certification |
| "Live Gemini vision/text verified in this session" | **SUPPORTED** | Verified via `.env`: text RAG (`42.9s`, cited `s3-b-lecture15-isometric-projection` p.10) & multimodal PNG (`34.2s`, accurate shape/line recognition) |
| "All original backup-zip assets restored & verified" | **SUPPORTED** | 30 files restored from `da73217e-fef5-4cf2-baef-0e9005b4a90a.zip`; `test_nd_bhatt_audit.py` + `test_source_registry.py` pass `12/12` |
| "Remote GitHub backup pushed" | **BLOCKED** | Local commit + tag + bundle complete; remote push blocked without cached HTTPS credentials |
