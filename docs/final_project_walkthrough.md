# EG-AI Architecture, Dataset & Deployment Guide

## System Architecture

```text
Engineering drawing / screenshot (PNG/JPG/WEBP/PDF)
             +
2D DXF representation (ezdxf)
             +
3D STEP / STL / IGES representation
             +
141-KU EG Corpus + 20-Proc AutoCAD Extension
             |
             v
UnifiedEngineeringRepresentation (OBSERVED / RETRIEVED / INFERRED / VERIFIED / UNKNOWN)
             |
             v
Deterministic BIS SP 46 Verification + 5-Variant Cross-Modal Correspondence Engine
             |
             v
Evidence-Grounded FastAPI Response / Gemini Multimodal Reasoning
```

## Quick Start (Windows)

```powershell
Set-Location "C:\Users\LENOVO\Documents\EG-AI-recovery"
.\start_egai.ps1
```

Or manually:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

To enable live Gemini text and multimodal vision reasoning, create `.env` with:

```env
EGAI_LLM_PROVIDER=gemini
EGAI_LLM_MODEL=gemini-3.6-flash
EGAI_LLM_TIMEOUT=60
EGAI_API_KEY=<your-gemini-api-key>
```

## Dataset Acquisition & Provenance

Run the selective Hugging Face metadata & download helper (does NOT clone the full 63,991-file repository):

```powershell
.\.venv\Scripts\python.exe scripts/acquire_eccv_cad_data.py 18
```

Source: `https://huggingface.co/datasets/jingwei-xu-00/eccv2026-cad-challenge-data` (verified accessible, revision `a2192fa8d0f24c76429f6b07804099dc01b1a292`).

## Deployment Notes (Low-Memory Constraints)

A 512 MiB RAM container cannot comfortably load PyTorch + `sentence-transformers` + `CrossEncoder` + `ezdxf` + `trimesh` simultaneously. Recommended alternatives:
1. Higher-memory container (≥ 2 GiB RAM) for full local retrieval + CAD.
2. Split architecture: lightweight FastAPI CAD/verification frontend + remotely hosted embedding/reranking or Gemini API service.
