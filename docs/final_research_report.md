# Engineering Graphics AI (EG-AI) — Final Research & Reconstruction Report

## Executive Summary

This repository (`C:\Users\LENOVO\Documents\EG-AI-recovery`) has been reconstructed and extended from recovered baseline commit `4d3aa7a` (original 141-KU RAG system) into a modular multi-capability Engineering Graphics AI platform supporting:

1. **Theory & Procedures RAG** (preserved 141-KU corpus, hybrid retrieval + thread-safe cached CrossEncoder reranking).
2. **AutoCAD Procedural Extension** (20 structured, Autodesk-referenced procedures kept strictly separate from the 141-KU benchmark).
3. **Visual Drawing & Screenshot Understanding** (PNG/JPG/WEBP/PDF validation, magic-byte checks, PyMuPDF rendering, inline multimodal Gemini vision forwarding).
4. **Deterministic Drawing Verification** (6 BIS SP 46-referenced rules with explicit `PASS/WARN/FAIL/UNKNOWN/NOT_EVALUABLE` verdicts and educational disclaimer).
5. **2D CAD Intelligence** (`ezdxf`-based DXF extraction, units, layers, blocks, closed profiles, concentric groups, probable view clustering; honest DWG header-only detection).
6. **3D CAD Intelligence** (pure-Python ISO 10303-21 STEP indexer with explicit `APPROXIMATE_CARTESIAN_EXTREMA` labeling; `trimesh`-backed STL analyzer; IGES structural counter; optional OpenCASCADE/OCP detection hook).
7. **Unified Cross-Modal Correspondence Engine** implementing all 5 experimental variants: `count_baseline`, `conservative` (Phase 7 style), `strong_feature` (Phase 8 style), `lateral_cylinder` (Phase 9 style), and `spatial_orientation`.

## Recovered Baseline & Asset Status

- **Repository commit baseline:** `4d3aa7a` (tagged `baseline-recovered-4d3aa7a`).
- **S1 checksum fix:** Restored LF line endings on `data/raw/spce/es_btm101_curriculum_record.json` so its SHA-256 matches `2d3363ff46718b50f8b03b837cf1d63a175365ac6c7e86e5a110294626d664a7` exactly. Added `.gitattributes` to enforce LF on checksum-sensitive source/data files.
- **Missing external backup archive:** `da73217e-fef5-4cf2-baef-0e9005b4a90a.zip` was not present on disk in Downloads/Documents/Desktop. Therefore the following original files remain **MISSING** (causing the 4 `test_nd_bhatt_audit.py` failures and 1 `test_source_registry.py` missing-file error):
  - `data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf`
  - `data/processed/nd_bhatt_audit/`
  - `data/raw/iitkgp/isom.pdf` (`S4-B`)
  - `data/raw/libretexts/introduction_to_engineering_drawing_and_design.html` (`S5-A`)
  - `data/raw/szabist/lecture_07_engineering_geometry_part_2.pdf` (`S6`)
- **Live Gemini status:** Neither `EGAI_API_KEY` nor `GEMINI_API_KEY` is configured in the environment. Offline deterministic, CAD, verification, correspondence, and API endpoint workflows are verified; live Gemini generation requires supplying a valid API key in `.env`.
- **ECCV 2026 CAD Challenge dataset:** Metadata probe succeeded (`jingwei-xu-00/eccv2026-cad-challenge-data`, revision `a2192fa8d0f24c76429f6b07804099dc01b1a292`, 63,991 files). Selective acquisition script provided at `scripts/acquire_eccv_cad_data.py`.

## Scientific Honesty & Limitations

- Synthetic benchmark results in `data/evaluation/scientific_validation/validation_results.json` are **explicitly labeled synthetic fixtures**, NOT real-world ECCV 2026 blind evaluation results.
- Pure-Python STEP indexing does NOT compute exact B-Rep bounding boxes, solid volumes, or surface areas; those require an OpenCASCADE (`OCP`) kernel.
- DWG header detection never claims geometry parsing.
- Drawing verification rules are educational BIS SP 46-referenced checks, not formal industrial standards certification.

## Future Research Vision (Not Currently Completed)

1. Parametric engineering drawing generation.
2. Text-to-CAD generation.
3. Automated drawing correction.
4. Deeper geometric reasoning with a full OpenCASCADE B-Rep kernel.
5. Engineering Graphics-specific tokenization and structured CAD representations.
6. Domain-specialized small language model fine-tuned/distilled on verified supervised data.
