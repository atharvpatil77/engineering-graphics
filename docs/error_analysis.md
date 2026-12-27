# EG-AI Error Analysis

## 1. Real-World Bugs Discovered & Fixed by Testing on ECCV 2026 CAD Data
1. **Windows CRLF silent drop in `ezdxf.read(StringIO)`**: SolidWorks/Windows CRLF DXF files returned **0 entities** when passed directly to `ezdxf.read(io.StringIO(...))`. Fixed in `src/engineering_graphics_ai/cad/dxf_analyzer.py` by normalizing `\r\n`/`\r` → `\n` prior to parsing. Entity extraction jumped from `0` to **72 circles, 307 arcs, and 2,552 lines** across 24 real DXF files (24/24 parsed).
2. **Whitespace in STEP `SI_UNIT` declarations**: SolidWorks STEP files emit `SI_UNIT ( .MILLI., .METRE. )` with internal spaces. Fixed in `src/engineering_graphics_ai/cad/step_analyzer.py` with whitespace-tolerant regex. Unit detection jumped from `0/24` to **24/24 (`MILLIMETERS`)**.
3. **False-alarm `MISMATCH` on lateral-only views without circles**: When lateral silhouette matching was disabled (`conservative`, `strong_feature`), empty circle lists produced false alarms instead of `UNDETERMINED`. Fixed in `src/engineering_graphics_ai/intelligence/correspondence.py`.

## 2. Primary Remaining Failure Mode on Real ECCV 2026 Pairs (Honest Negative Result)
- Example: `eccv2026_train_000000`:
  - DXF circles: `[5.3571, 5.3571, 5.3571, 5.3571]` mm (`bbox` = `205.18 × 161.71` mm, A4 paper-space sheet coordinates).
  - STEP cylinders: `[0.0964, 1.2214]` mm (`bbox` = `2.28 × 2.09 × 0.55`, normalized 3D coordinates).
  - Ratio: `5.3571 / 0.0964 ≈ 55.57×`.
- **Why not hard-coded?** Scientific validation prohibits hard-coding dataset-specific scale factors. True general scale recovery requires either explicit DXF `DIMENSION` / title-block scale annotations (`0` DXF `DIMENSION` entities exist across the 24 ECCV samples) or a validated multi-view scale-invariant registration step.
- **Secondary observation**: 2/16 real `test_fresh` pairs abstained (`UNDETERMINED`, cov `87.5%`) when circular/cylindrical features were absent.

## 3. Dense Parallel Slot Pattern Failure Mode
- In `lateral_cylinder`, dense parallel line drawings (280 lines) produced `1/6` false acceptance (`FACC`) on synthetic tests.
- Adding uncorroborated dense-pattern suppression and axis-alignment in `spatial_orientation` eliminated that false acceptance (`0/6`).

## 4. Missing Historical Source Assets
- `da73217e-fef5-4cf2-baef-0e9005b4a90a.zip` was absent on disk, causing 4 failures in `tests/test_nd_bhatt_audit.py` and 1 missing-file error (`S4-B`) in `tests/test_source_registry.py`.
