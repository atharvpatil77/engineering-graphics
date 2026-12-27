"""FastAPI routing definitions for the Engineering Graphics AI Web Application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.service import get_ai_service
from engineering_graphics_ai.cad import (
    analyze_dxf_bytes,
    analyze_iges_bytes,
    analyze_step_bytes,
    analyze_stl_bytes,
    detect_dwg,
    has_opencascade_backend,
)
from engineering_graphics_ai.intelligence import CorrespondenceConfig
from engineering_graphics_ai.knowledge_autocad import load_autocad_procedures
from engineering_graphics_ai.reasoning import build_unified_representation
from engineering_graphics_ai.visual import MAX_UPLOAD_BYTES, inspect_visual_bytes

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = PROJECT_ROOT / "templates"


class ChatRequest(BaseModel):
    """Chat question payload."""
    question: str = Field(min_length=1, max_length=2000, description="Engineering Graphics question.")


class ChatResponse(BaseModel):
    """Chat answer response."""
    answer: str
    status: str = "ok"


async def _read_upload_bounded(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Safely read an uploaded file with an enforced size limit."""
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File '{upload.filename}' exceeds {max_bytes // (1024 * 1024)} MiB upload limit.",
        )
    if not data:
        raise HTTPException(status_code=400, detail=f"File '{upload.filename}' is empty.")
    return data


def _safe_filename(name: str | None, fallback: str) -> str:
    return Path(name or fallback).name or fallback


@router.post("/api/chat", response_model=ChatResponse)
async def api_chat(payload: ChatRequest) -> dict[str, Any]:
    """Execute grounded question answering through the production RAG pipeline."""
    service = get_ai_service()
    result = await run_in_threadpool(service.answer_question, payload.question)
    return {
        "answer": result["answer"],
        "status": result.get("status", "ok"),
    }


@router.post("/api/image_chat")
async def api_image_chat(
    file: UploadFile = File(...),
    question: str = Form("Describe this engineering drawing, visible views, features, and any uncertainties."),
) -> dict[str, Any]:
    """Validate an uploaded image/PDF drawing and run multimodal RAG reasoning."""
    filename = _safe_filename(file.filename, "drawing.png")
    data = await _read_upload_bounded(file)
    try:
        obs, images_for_llm = await run_in_threadpool(inspect_visual_bytes, filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    service = get_ai_service()
    answer = (
        f"Visual upload validated ({obs.media_type}, {obs.width}x{obs.height}px"
        f"{f', {obs.page_count} page(s)' if obs.page_count else ''}). "
    )
    source_mode = "deterministic_metadata_only"

    if service.provider_mode == "gemini" and hasattr(service.provider, "generate_multimodal"):
        try:
            prompt = (
                "You are an Engineering Graphics AI assistant. Inspect the attached drawing image carefully. "
                "Report ONLY what is clearly observable (drawing type, projection views, visible features, "
                "legible dimensions, line types). Never invent unreadable dimensions or hidden geometry. "
                f"List uncertainties explicitly.\n\nUser question: {question}"
            )
            answer = await run_in_threadpool(service.provider.generate_multimodal, prompt, images_for_llm)
            source_mode = "live_gemini_multimodal"
        except Exception as exc:
            answer += f"Live Gemini vision call failed ({exc}). Please verify API key/network."
            source_mode = "provider_error"
    else:
        answer += (
            "Live Gemini vision reasoning is currently unavailable because the server is running in "
            f"'{service.provider_mode}' mode (no EGAI_API_KEY/GEMINI_API_KEY configured). "
            "Set EGAI_LLM_PROVIDER=gemini and EGAI_API_KEY to send the original image for full multimodal reasoning."
        )

    return {
        "status": "ok",
        "filename": filename,
        "source": source_mode,
        "observation": obs.model_dump(),
        "answer": answer,
        "images_prepared_count": len(images_for_llm),
    }


@router.post("/api/analyze_dxf")
async def api_analyze_dxf(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse and verify a 2D DXF engineering drawing."""
    filename = _safe_filename(file.filename, "drawing.dxf")
    if not filename.lower().endswith(".dxf"):
        if filename.lower().endswith(".dwg"):
            data = await _read_upload_bounded(file)
            return {"status": "unsupported_geometry", "dwg": detect_dwg(data, filename)}
        raise HTTPException(status_code=400, detail="Only .dxf files are supported for 2D geometry extraction.")
    data = await _read_upload_bounded(file)
    rep, _ = await run_in_threadpool(build_unified_representation, dxf_file=(filename, data))
    return {
        "status": "ok",
        "cad_2d": rep.cad_2d.model_dump() if rep.cad_2d else None,
        "verification_findings": [f.model_dump() for f in rep.verification_findings],
        "evidence_chain": [e.model_dump() for e in rep.evidence_chain],
        "limitations": rep.limitations,
    }


@router.post("/api/analyze_step")
async def api_analyze_step(file: UploadFile = File(...)) -> dict[str, Any]:
    """Index and inspect a 3D STEP/STP CAD model."""
    filename = _safe_filename(file.filename, "model.stp")
    if not filename.lower().endswith((".step", ".stp")):
        raise HTTPException(status_code=400, detail="Only .step/.stp files are supported on this endpoint.")
    data = await _read_upload_bounded(file)
    cad_3d = await run_in_threadpool(analyze_step_bytes, data, filename)
    return {
        "status": "ok",
        "cad_3d": cad_3d.model_dump(),
        "limitations": cad_3d.limitations,
    }


@router.post("/api/analyze_model")
async def api_analyze_model(file: UploadFile = File(...)) -> dict[str, Any]:
    """Analyze STEP, STL, IGES models, or detect DWG headers honestly."""
    filename = _safe_filename(file.filename, "model")
    lower = filename.lower()
    data = await _read_upload_bounded(file)
    if lower.endswith((".step", ".stp")):
        res = await run_in_threadpool(analyze_step_bytes, data, filename)
        return {"status": "ok", "cad_3d": res.model_dump()}
    if lower.endswith(".stl"):
        res = await run_in_threadpool(analyze_stl_bytes, data, filename)
        return {"status": "ok", "cad_3d": res.model_dump()}
    if lower.endswith((".iges", ".igs")):
        res = await run_in_threadpool(analyze_iges_bytes, data, filename)
        return {"status": "ok", "cad_3d": res.model_dump()}
    if lower.endswith(".dwg"):
        return {"status": "unsupported_geometry", "dwg": detect_dwg(data, filename)}
    raise HTTPException(
        status_code=400,
        detail="Unsupported CAD format. Supported: .dxf, .step/.stp, .stl, .iges/.igs (and .dwg header detection).",
    )


@router.post("/api/analyze_drawing")
async def api_analyze_drawing(
    image_file: UploadFile | None = File(default=None),
    dxf_file: UploadFile | None = File(default=None),
    cad_3d_file: UploadFile | None = File(default=None),
    question: str = Form(""),
    variant: str = Form("spatial_orientation"),
) -> dict[str, Any]:
    """Combined cross-modal drawing verification and 2D-3D correspondence endpoint."""
    if image_file is None and dxf_file is None and cad_3d_file is None:
        raise HTTPException(
            status_code=400,
            detail="Upload at least one file (image_file, dxf_file, or cad_3d_file).",
        )

    v_arg = (_safe_filename(image_file.filename, "drawing.png"), await _read_upload_bounded(image_file)) if image_file else None
    d_arg = (_safe_filename(dxf_file.filename, "drawing.dxf"), await _read_upload_bounded(dxf_file)) if dxf_file else None
    m_arg = (_safe_filename(cad_3d_file.filename, "model.stp"), await _read_upload_bounded(cad_3d_file)) if cad_3d_file else None

    allowed_variants = {"count_baseline", "conservative", "strong_feature", "lateral_cylinder", "spatial_orientation"}
    safe_variant = variant if variant in allowed_variants else "spatial_orientation"

    try:
        rep, _ = await run_in_threadpool(
            build_unified_representation,
            query=question or None,
            visual_file=v_arg,
            dxf_file=d_arg,
            cad_3d_file=m_arg,
            correspondence_config=CorrespondenceConfig(variant=safe_variant),  # type: ignore[arg-type]
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "ok",
        "representation": rep.model_dump(),
    }


@router.get("/api/health")
async def api_health() -> dict[str, Any]:
    """Return system status and high-level safe diagnostic metadata."""
    return {
        "status": "online",
        "system_name": "Engineering Graphics AI (EG-AI)",
        "subsystem": "EG-AI CORE v2.0",
        "knowledge_units_indexed": 141,
        "autocad_procedures_indexed": len(load_autocad_procedures()),
        "opencascade_backend_available": has_opencascade_backend(),
        "supported_formats": ["PNG", "JPG", "WEBP", "PDF", "DXF", "STEP", "STL", "IGES", "DWG (header detection only)"],
        "retrieval_pipeline": (
            "Hybrid Vector + HP/VP Precision Signals"
            + (" + Neural Cross-Encoder Reranker" if get_ai_service().settings.enable_reranker else " (CrossEncoder optional)")
            + " + AutoCAD Extension"
        ),
        "grounding": "Strict BIS-Compliant Engineering Knowledge Corpus",
    }


@router.get("/api/topics")
async def api_topics() -> list[dict[str, Any]]:
    """Return the 6 curated Engineering Graphics topic cards with sample prompts."""
    return [
        {
            "id": "01",
            "title": "Projections",
            "subtitle": "Points • Lines • Planes • Solids",
            "description": "Orthographic projection in 1st & 3rd angle, true lengths, inclinations (θ, φ), apparent angles, traces, and polyhedra positions.",
            "sample_prompt": "Explain the characteristics of front view and top view of a line parallel to both HP and VP.",
        },
        {
            "id": "02",
            "title": "Isometric",
            "subtitle": "Isometric Projection • Isometric Scale",
            "description": "Isometric axes (120° apart), construction of isometric scale (cos 45° / cos 30° = 0.816), isometric projection of spheres and composite solids.",
            "sample_prompt": "What is an isometric scale and how is its ratio derived?",
        },
        {
            "id": "03",
            "title": "Engineering Curves",
            "subtitle": "Cycloid • Involute • Parabola • Ellipse",
            "description": "Locus of points, conics (eccentricity e < 1, e = 1, e > 1), cycloids, epicycloids, hypocycloids, involutes of polygons & circles, and spirals.",
            "sample_prompt": "What is a cycloid and how is its normal and tangent drawn at any point?",
        },
        {
            "id": "04",
            "title": "Sections",
            "subtitle": "Sections of Solids • Sectional Views",
            "description": "Cutting planes (AIP, AVP), true shape of sections by auxiliary projection, hatching conventions (45° thin continuous lines), and sectional views.",
            "sample_prompt": "Explain the auxiliary plane procedure for determining the true shape of a section.",
        },
        {
            "id": "05",
            "title": "Development",
            "subtitle": "Development of Surfaces",
            "description": "Unfolding lateral surfaces of prisms, cylinders (parallel-line method), pyramids, cones (radial-line method), and transition pieces (triangulation).",
            "sample_prompt": "Explain the radial-line development method for a right circular cone.",
        },
        {
            "id": "06",
            "title": "Construction",
            "subtitle": "Step-by-Step Geometric Procedures",
            "description": "Dividing lines proportionally, tangents to circles & arcs, inscribing regular polygons in circles, semicircle method, and diagonal scales.",
            "sample_prompt": "Describe how to construct a regular polygon of a given side length AB using the semicircle method.",
        },
    ]


def _render_template(filename: str) -> HTMLResponse:
    """Helper to load and return an HTML template file."""
    path = TEMPLATES_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Template {filename} not found")
    content = path.read_text(encoding="utf-8")
    return HTMLResponse(content=content)


@router.get("/", response_class=HTMLResponse)
async def index_page(request: Request) -> HTMLResponse:
    """Render the cinematic futuristic Engineering Graphics landing page."""
    return _render_template("index.html")


@router.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request) -> HTMLResponse:
    """Render the interactive CAD/AI workstation chat interface."""
    return _render_template("chat.html")


@router.get("/architecture", response_class=HTMLResponse)
async def architecture_page(request: Request) -> HTMLResponse:
    """Render the interactive system architecture block diagram."""
    return _render_template("architecture.html")
