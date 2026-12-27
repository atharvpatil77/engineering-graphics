# EG-AI Dataset Provenance & Permitted-Use Records

## 1. Original 141-KU Engineering Graphics Corpus
- **128 KUs** (`S3-B`): IIT Guwahati ME111 lecture PDFs in `data/raw/iitg/` (all 10 PDFs present & SHA-256 verified).
- **13 KUs** (`ND_BHATT`): Audited curriculum extensions in `data/knowledge/nd_bhatt/knowledge_units.jsonl`.
- **S1 Syllabus Record**: `data/raw/spce/es_btm101_curriculum_record.json` (LF bytes restored; SHA-256 verified `2d3363ff46718b50f8b03b837cf1d63a175365ac6c7e86e5a110294626d664a7`).
- **Missing external backup assets** (absent because `da73217e-fef5-4cf2-baef-0e9005b4a90a.zip` is not on disk):
  - `data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf`
  - `data/processed/nd_bhatt_audit/`
  - `data/raw/iitkgp/isom.pdf` (`S4-B`)
  - `data/raw/libretexts/introduction_to_engineering_drawing_and_design.html` (`S5-A`)
  - `data/raw/szabist/lecture_07_engineering_geometry_part_2.pdf` (`S6`)

## 2. Versioned AutoCAD Procedural Extension (20 Procedures)
- File: `data/knowledge_extensions/autocad/procedures.jsonl`
- Scope: 2D draw/modify, layers/blocks/OSNAPs, dimensioning, orthographic/isometric drafting, 3D solids (`EXTRUDE`, `REVOLVE`, `UNION`, `SUBTRACT`), units/layouts/plotting, troubleshooting.
- Provenance: Authored procedural summaries referencing Autodesk AutoCAD official command documentation. Kept strictly separate from the 141-KU benchmark.

## 3. ECCV 2026 CAD Challenge Real-World Pilot (24 Paired Samples)
- Source: `https://huggingface.co/datasets/jingwei-xu-00/eccv2026-cad-challenge-data`
- Pinned Git Revision (SHA): `a2192fa8d0f24c76429f6b07804099dc01b1a292`
- Total repository files listed: `63,991` (`9,271` DXF/PDF/SVG, `8,344` STEP).
- Selectively acquired pilot: **24 genuine 4-format pairs (96 files)** from the training split (`000000`–`000023`), each containing `SVG`, `PDF`, `DXF`, and `STEP`.
- Split assignment (no overlap, verified by SHA-256 leakage checker):
  - `dev`: 8 pairs (`000000`–`000007`)
  - `test_fresh`: 16 pairs (`000008`–`000023`)
- Manifest: `data/manifests/eccv2026_pilot_manifest.json` (committed, contains SHA-256 hashes, sizes, pairing evidence).
- Raw third-party files: `data/raw/eccv2026_cad_challenge/` (**excluded from Git** via `.gitignore`).
- Licensing note: The repository root `LICENSE` file is empty. Per `ACKNOWLEDGEMENTS_AND_LICENSES.md`, assets derive from **7,614 Thingiverse sources** with source-level attribution in `metadata/license_attribution/`. Raw third-party files are therefore not redistributed in this Git repository.
- Reproducible acquisition command:
  ```powershell
  .\.venv\Scripts\python.exe scripts/acquire_eccv_cad_data.py 24
  ```

## 4. Synthetic Geometric Fixtures
- Generated deterministically inside `scripts/run_scientific_validation.py` and `tests/test_egai_v2_reconstruction.py`.
- Always explicitly labeled `EXPLICIT_SYNTHETIC_FIXTURE_BENCHMARK` and never mixed with real-world ECCV evaluation metrics.
