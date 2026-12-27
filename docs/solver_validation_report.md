# EG Agent v4.0 — Independent 180-Problem Analytical Solver Validation Report

Artifact: `data/evaluation/scientific_validation/v4_solver_180_benchmark.json`  
Runner: `scripts/run_v4_solver_benchmark.py`  
Ground-truth method: **Closed-form analytical equations independent of the solver** (never calling the solver under evaluation to generate targets).

## Results Summary

- **Total problems:** `180` (20 per family across all 9 families)
- **Initial run:** `175/180 (97.22%)` — caught a substring bug where `"triangular"` did not match `"triangle"` in `planes` (`15/20`).
- **After fix:** **`180/180 (100.00%)`**, **`routing = 100.00%`**, **`176` SVG drawings generated** (4 legitimate abstentions: 2 incomplete, 2 impossible `θ + φ > 90°`), total runtime **`32.7 ms`** (`0.18 ms/problem`).

| Solver Family | Passed / Total | Scope |
|---|---:|---|
| `points` | 20/20 | All 4 quadrants, HP/VP distances |
| `lines` | 20/20 | 16 valid midpoint lines + 2 incomplete + 2 impossible `θ+φ>90°` |
| `planes` | 20/20 | Triangular, square, pentagonal, hexagonal laminae |
| `solids` | 20/20 | Cylinder & cone resting vertically on HP |
| `sections` | 20/20 | Cylinder cut by inclined AIP (true ellipse shape) |
| `development` | 20/20 | 10 cone (radial-line) + 10 cylinder (parallel-line) |
| `curves` | 20/20 | Cycloid, involute, ellipse, parabola, hyperbola |
| `scales` | 20/20 | Representative fraction (RF) |
| `isometric` | 20/20 | Isometric foreshortening (`√(2/3)`) |

*Honest note:* Template-based benchmark verifies mathematical accuracy across canonical undergraduate formulations; it does **not** prove universal accuracy on arbitrary unseen free-form word problems.
