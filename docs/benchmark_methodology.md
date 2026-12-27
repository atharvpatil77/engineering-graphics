# EG-AI Benchmark Methodology

## 1. Separation of Data Regimes
- **Synthetic fixture suite** (`scripts/run_scientific_validation.py`): Unit and ablation sanity checks with exact analytical ground truth (10 genuine + 6 controlled negatives).
- **Real-world ECCV 2026 pilot** (`scripts/run_real_world_benchmarks.py`): 24 genuine paired DXF+STEP models split strictly into:
  - `dev`: 8 genuine pairs + 4 within-split controlled negatives (12 cases)
  - `test_fresh`: 16 genuine pairs + 8 within-split controlled negatives (24 cases)
- **Original 98-question RAG benchmark**: `data/evaluation/gold_questions_98.jsonl` (141-KU corpus, untouched).
- **AutoCAD extension probes**: 10 targeted command/troubleshooting queries over `data/knowledge_extensions/autocad/procedures.jsonl`.

## 2. Leakage Prevention
- `CADDatasetManifest.check_no_split_leakage()` verifies zero SHA-256 file overlap across splits.
- Controlled negatives for `test_fresh` are constructed exclusively from models inside `test_fresh` (wrong-model pairing swaps only within `test_fresh`).
- Thresholds and aggregation rules are never tuned on `test_fresh`.

## 3. Ground-Truth Method & Confidence Labels
- Genuine ECCV pairs: `official_dataset_pairing_metadata` (`high_source_pairing`) — matching anonymized stem across `train/techdraw/{svg,pdf,dxf}` and `train/target_step`.
- Controlled negatives: deterministic programmatic perturbations (`wrong_model_pairing`, `missing_geometry`, `incorrect_circular_feature`, `scale_inconsistency`).
- Note: Independent expert human CAD annotation is not yet available; all geometric feature-level labels beyond source pairing remain **automated / pending human review**.

## 4. Metrics & Denominators
- **Decisive coverage (genuine):** `(genuine_as_MATCH + genuine_as_MISMATCH) / n_genuine`, with Wilson 95% CI.
- **MATCH precision:** `TP / (TP + FP)`.
- **MATCH recall:** `TP / n_genuine`.
- **MATCH F1:** `2 * P * R / (P + R)`.
- **False alarm rate (genuine):** `genuine_as_MISMATCH / n_genuine`.
- **False acceptance rate (negative):** `negative_as_MATCH / n_negative`.
- **Mismatch detection rate (negative):** `negative_as_MISMATCH / n_negative`.
- **Accuracy among decisive:** `(TP + TN) / (TP + FA + FP + TN)`.
- **Retrieval metrics:** Recall@1/3/5, MRR, nDCG@5.
