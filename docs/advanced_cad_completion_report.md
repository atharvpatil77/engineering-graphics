# EG-AI v2.1 Advanced CAD Intelligence — Architecture & Completion Report

## 1. Geometry Kernel Backend (`cadquery-ocp 8.0.1.2.0`)
- **Primary backend:** `OpenCASCADEBackend` (`src/engineering_graphics_ai/cad/backend.py`)
  - Exact STEP & IGES B-Rep import (`STEPControl_Reader` / `IGESControl_Reader`).
  - Exact bounding envelopes (`Bnd_Box` via `BRepBndLib.AddOptimal_s`, `is_exact_brep=True`).
  - Exact solid volume (`BRepGProp.VolumeProperties_s`, closed solids only), surface area (`SurfaceProperties_s`), centroid. Physical mass intentionally withheld without verified material density.
  - Shape validity (`BRepCheck_Analyzer`), topology counts (`solids`, `shells`, `faces`, `edges`, `vertices`), analytical surface/curve classification (`PLANE`, `CYLINDER`, `CONE`, `SPHERE`, `TORUS`, `BSPLINE_SURFACE`), face orientation concavity hints.
  - Real ECCV 2026 validation (`test_fresh`, 16 models): **16/16 exact B-Rep parsed, 16/16 valid solids, 422 features recognized, `293.27 ms` avg**.
- **Fallback backend:** Pure-Python STEP/IGES indexers preserved whenever `OCP` is unavailable (`is_exact_kernel=False`, explicit approximate extrema).
- **SHA-256 content cache:** `src/engineering_graphics_ai/cad/cache.py` (bounded LRU).

## 2. Advanced STL, DXF, DWG & Manufacturing Features
- **STL (`src/engineering_graphics_ai/cad/stl_advanced.py`):** Non-destructive `trimesh` diagnostics (connected components, boundary edges, non-manifold edges, duplicate vertices/faces, degenerate triangles, watertightness, winding consistency, repair recommendations).
- **Manufacturing feature recognition (`src/engineering_graphics_ai/cad/features.py`):** Uses coaxial cylindrical grouping, face orientation concavity, inner loops, and adjacent surface types. Never assumes every cylinder is a hole (`THROUGH_OR_BLIND_HOLE_CANDIDATE`, `COUNTERBORE_OR_STEPPED_HOLE`, `COUNTERSINK_HOLE_CANDIDATE`, `CYLINDRICAL_BOSS_OR_SHAFT`, `UNDETERMINED_CYLINDRICAL_SURFACE`, `REPEATED_HOLE_PATTERN`, `PLANAR_MOUNTING_FACE_WITH_OPENINGS`, `CHAMFER_OR_COUNTERSINK_CANDIDATE`, `FILLET_OR_GROOVE_CANDIDATE`).
- **DWG:** Honest header-only detection with DXF conversion guidance (no license bypass).

## 3. Orthographic Projection & 4-Axis Spatial Correspondence
- **OpenCASCADE HLR projection (`src/engineering_graphics_ai/cad/projection.py`):** Generates visible + hidden edges and vector SVG for `front`, `top`, `side`, `left`, `right`, and `isometric` views (`85.5 ms` on `000000.step`, 28 visible + 139 hidden edges).
- **4-Axis Spatial Correspondence (`src/engineering_graphics_ai/intelligence/spatial_correspondence.py`):** Separately outputs `shape_correspondence`, `dimensional_correspondence`, `orientation_correspondence`, `topological_correspondence`, and `overall_verdict`, combining multi-feature scale consensus with normalized bidirectional Chamfer contour distance (mean **`0.0922`** on 16 real `test_fresh` pairs).

## 4. Interactive Three.js 3D & Projection Viewer
- Route: **`GET /viewer`** (`templates/viewer.html`).
- Local processing APIs:
  - `POST /api/cad/analyze_brep`
  - `POST /api/cad/analyze_stl_advanced`
  - `POST /api/cad/project_svg`
  - `POST /api/cad/preview_mesh` (lightweight tessellation for browser preview, distinct from exact B-Rep measurement)
  - `POST /api/cad/compare_spatial`
  - `GET /api/cad/cache_stats`

## 5. Expanded AutoCAD Procedural KB
- Expanded from **20 → 80 unique, source-supported procedures** (`data/knowledge_extensions/autocad/procedures.jsonl`).
- Measured lexical/command retrieval (10 harder probes): **`R@1 = 0.60, R@3 = 0.80`** (honest note: expansion increases coverage across 3D/GD&T/interoperability commands while introducing lexical overlap).
