# EG Agent v4.0 — Professor Demonstration Guide

1. **Start the server:**
   ```powershell
   Set-Location "C:\Users\LENOVO\Documents\EG-AI-recovery"
   .\start_egai.ps1
   ```
2. **Demo 1 — Deterministic Straight-Line Solver & Dual Trace Ambiguity** (`/chat`):
   - Paste: *"The midpoint M of a straight line AB is 60 mm above HP and 50 mm in front of VP. The line measures 80 mm in length and is inclined at 30° to HP and 45° to VP."*
   - Highlight: `VERIFIED SOLVER` badge, exact values (`FV=56.5685 mm`, `TV=69.2820 mm`, both HT/VT orientations!), **step-by-step `▶ PLAY` animation**, `[ DIMS ]` toggle, **`SVG / PNG / PDF / DXF`** downloads, and expandable **`[ TOOL EXECUTION REPORT ]`**.
3. **Demo 2 — Cone Development & Curves** (`/chat`):
   - Ask: *"Develop the lateral surface of a cone of diameter 40 mm and height 60 mm."*
   - Ask: *"Construct an epicycloid for generating diameter 40 mm and directing diameter 120 mm."*
4. **Demo 3 — Screenshot-to-Solution (Paperclip / Ctrl+V)** (`/chat`):
   - Upload or paste a screenshot of a problem statement. Point out local CPU OCR (`rapidocr-onnxruntime`) fallback working even if Gemini quota is hit.
5. **Demo 4 — Exact OpenCASCADE B-Rep & Three.js 3D Viewer** (`/viewer`):
   - Upload a real ECCV `.step` file (`data/raw/eccv2026_cad_challenge/train/target_step/000000.step`).
   - Show interactive 3D rotation, wireframe toggle, exact volume (`0.278566`), `Bnd_Box`, 11 recognized features, and exact OpenCASCADE HLR orthographic SVG projection.
6. **Honest Limitations to Mention:**
   - Educational prototype (not formal BIS/ISO certification).
   - Native DWG geometry requires DXF conversion.
   - Cloud deployment needs ≥ 2 GiB RAM (measured `548.7 MB` RSS exceeds 512 MiB free tier).
