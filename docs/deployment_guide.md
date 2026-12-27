# EG-AI Deployment Guide

## 1. Local Windows Workstation (Recommended)
```powershell
Set-Location "C:\Users\LENOVO\Documents\EG-AI-recovery"
.\start_egai.ps1
```
Or explicitly:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 2. Environment Configuration (`.env`)
```env
EGAI_LLM_PROVIDER=gemini          # or "mock" for offline testing
EGAI_LLM_MODEL=gemini-3.6-flash
EGAI_LLM_TIMEOUT=60
EGAI_API_KEY=<your-gemini-api-key>
```
Never commit `.env` or API keys to Git.

## 3. Health Check & API Endpoints
- `GET /api/health` — returns corpus size, AutoCAD procedure count, OpenCASCADE availability, and supported formats.
- `POST /api/chat` — grounded EG theory & AutoCAD procedural Q&A.
- `POST /api/image_chat` — PNG/JPG/WEBP/PDF validation + multimodal Gemini vision (when configured).
- `POST /api/analyze_dxf` — 2D DXF entity/feature extraction + BIS SP 46-referenced verification.
- `POST /api/analyze_step` — 3D STEP entity/topology indexing (pure-Python fallback).
- `POST /api/analyze_model` — STEP/STL/IGES analysis + honest DWG header detection.
- `POST /api/analyze_drawing` — combined visual + DXF + STEP correspondence & verification.

## 4. Low-Memory Cloud Hosting (512 MiB RAM Limit)
PyTorch + `sentence-transformers` + `CrossEncoder` + `ezdxf` + `trimesh` exceed a 512 MiB RAM container during peak loading. Practical alternatives:
1. **Higher-memory container (≥ 2 GiB RAM)** for full monolithic local retrieval + CAD.
2. **Split runtime**: Lightweight FastAPI service (CAD parsing + deterministic verification + Gemini API) on 512 MiB, paired with an external embedding/reranking microservice.
3. **Local-only CPU workstation mode** (8 GB RAM laptop) with thread-safe cached transformer instances.
