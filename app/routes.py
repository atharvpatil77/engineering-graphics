"""FastAPI routing definitions for the Engineering Graphics AI Web Application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.service import get_ai_service
from engineering_graphics_ai.agent import run_eg_agent
from engineering_graphics_ai.drawing import (
    GLOBAL_SCENE_STORE,
    export_dxf,
    export_pdf,
    export_png,
    export_svg,
)
from engineering_graphics_ai.solver.library import SOLVER_CAPABILITIES
from engineering_graphics_ai.cad import (
    analyze_dxf_bytes,
    analyze_iges_bytes,
    analyze_step_bytes,
    analyze_stl_bytes,
    detect_dwg,
    has_opencascade_backend,
)
from engineering_graphics_ai.cad.backend import (
    analyze_cad_with_backend,
    is_ocp_available,
    tessellate_for_preview,
)
from engineering_graphics_ai.cad.cache import GLOBAL_CAD_CACHE
from engineering_graphics_ai.cad.projection import project_cad_to_2d
from engineering_graphics_ai.cad.stl_advanced import analyze_stl_advanced
from engineering_graphics_ai.intelligence import CorrespondenceConfig
from engineering_graphics_ai.intelligence.spatial_correspondence import compare_spatial_4axis
from engineering_graphics_ai.knowledge_autocad import (
    format_autocad_context,
    load_autocad_procedures,
    retrieve_autocad_procedures,
)
from engineering_graphics_ai.reasoning import build_unified_representation
from engineering_graphics_ai.verification import verify_drawing
from engineering_graphics_ai.visual import MAX_UPLOAD_BYTES, inspect_visual_bytes
from engineering_graphics_ai.visual.ocr import extract_text_local_ocr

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
    source: str | None = None
    badge: str | None = None
    problem_family: str | None = None
    svg_diagram: str | None = None
    export_id: str | None = None
    max_step: int = 1
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)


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
    """Execute grounded question answering through the v3.0 tool-driven EG Agent."""
    service = get_ai_service()
    agent_res = await run_in_threadpool(run_eg_agent, payload.question, service)
    return {
        "answer": agent_res.answer,
        "status": agent_res.status,
        "source": agent_res.source,
        "badge": agent_res.badge,
        "problem_family": agent_res.problem_family,
        "svg_diagram": agent_res.svg_diagram,
        "export_id": agent_res.export_id,
        "max_step": agent_res.max_step,
        "tool_trace": [t.model_dump() for t in agent_res.tool_trace],
    }


@router.post("/api/v3/agent")
async def api_v3_agent(payload: ChatRequest) -> dict[str, Any]:
    """Structured v3.0 tool-driven engineering agent endpoint."""
    service = get_ai_service()
    agent_res = await run_in_threadpool(run_eg_agent, payload.question, service)
    return agent_res.model_dump()


@router.get("/api/v3/solvers")
async def api_v3_solvers() -> dict[str, Any]:
    """List all 9 deterministic Engineering Graphics solver families."""
    return {"version": "3.0.0", "product": "EG Agent", "solvers": SOLVER_CAPABILITIES}


@router.get("/api/v3/exports/{export_id}/{fmt}")
async def api_v3_export_drawing(export_id: str, fmt: str) -> Response:
    """Download a generated engineering drawing as SVG, PNG, PDF, or editable DXF."""
    scene = GLOBAL_SCENE_STORE.get(export_id)
    if scene is None:
        raise HTTPException(status_code=404, detail="Drawing export expired or not found.")
    fmt_l = fmt.lower()
    if fmt_l == "svg":
        return Response(content=export_svg(scene), media_type="image/svg+xml", headers={"Content-Disposition": f'attachment; filename="eg_agent_{export_id}.svg"'})
    if fmt_l == "png":
        return Response(content=await run_in_threadpool(export_png, scene), media_type="image/png", headers={"Content-Disposition": f'attachment; filename="eg_agent_{export_id}.png"'})
    if fmt_l == "pdf":
        return Response(content=await run_in_threadpool(export_pdf, scene), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="eg_agent_{export_id}.pdf"'})
    if fmt_l == "dxf":
        return Response(content=await run_in_threadpool(export_dxf, scene), media_type="application/dxf", headers={"Content-Disposition": f'attachment; filename="eg_agent_{export_id}.dxf"'})
    raise HTTPException(status_code=400, detail="Supported formats: svg, png, pdf, dxf.")


@router.post("/api/image_chat")
async def api_image_chat(
    file: UploadFile = File(...),
    question: str = Form(""),
) -> dict[str, Any]:
    """Validate an uploaded image/PDF drawing and run grounded multimodal RAG reasoning."""
    filename = _safe_filename(file.filename, "drawing.png")
    data = await _read_upload_bounded(file)
    try:
        obs, images_for_llm = await run_in_threadpool(inspect_visual_bytes, filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    clean_q = question.strip() or (
        "Analyze this engineering drawing or CAD screenshot thoroughly: identify what it represents, "
        "drawing type, visible geometric features, readable dimensions/annotations, completed vs missing elements, "
        "potential drawing mistakes and corrections, next construction steps, and AutoCAD command sequence."
    )

    service = get_ai_service()

    def _run_multimodal_rag() -> dict[str, Any]:
        # 0. Local CPU OCR extraction (works even when Gemini quota is exhausted!)
        ocr_result: dict[str, Any] = {"available": False, "text": "", "lines": [], "mean_confidence": 0.0, "backend": "skipped"}
        if images_for_llm:
            try:
                ocr_result = extract_text_local_ocr(images_for_llm[0][0])
            except Exception as exc:
                ocr_result = {"available": False, "text": "", "lines": [], "mean_confidence": 0.0, "backend": f"error:{exc}"}

        # Combine user question + OCR text for deterministic solver attempt
        combined_q = f"{question.strip()} {ocr_result.get('text', '')}".strip()
        from engineering_graphics_ai.solver.library import solve_v3
        ocr_solver = solve_v3(combined_q) if combined_q else None

        # 1. Deterministic visual verification findings
        findings = verify_drawing(visual=obs)
        findings_txt = "\n".join(
            f"- [{f.rule_id}] {f.title}: {f.verdict.value} — {f.observed_evidence}"
            for f in findings
        ) or "No deterministic warnings triggered on file metadata."

        # 2. Hybrid Precision Retrieval over the 141-KU Engineering Graphics corpus
        eg_chunks = []
        try:
            eg_chunks = service.retriever.search(clean_q, top_k=4)
        except Exception:
            eg_chunks = []
        eg_ctx = "\n\n".join(
            f"[{c.id}] {c.title}: {c.content[:450]}" for c in eg_chunks
        ) or "No matching EG knowledge units retrieved."

        # 3. AutoCAD procedural retrieval (80-procedure extension)
        ac_matches = retrieve_autocad_procedures(clean_q, top_k=3)
        ac_ctx = format_autocad_context(ac_matches) if ac_matches else "No directly matched AutoCAD procedures."

        # If local OCR extracted a complete deterministic numerical problem, return verified solver answer even without Gemini!
        if ocr_solver is not None and ocr_solver.matched:
            ocr_header = (
                f"**OCR Extracted Text** (`{ocr_result['backend']}`, conf=`{ocr_result['mean_confidence']}`):\n"
                f"> {ocr_result['text'][:400] or '(provided via text prompt)'}\n\n"
            )
            return {
                "status": "ok",
                "badge": "VERIFIED SOLVER" if not ocr_solver.is_incomplete else "UNDETERMINED",
                "filename": filename,
                "question_used": combined_q,
                "source": "local_ocr_deterministic_solver",
                "ocr": ocr_result,
                "observation": obs.model_dump(),
                "verification_findings": [f.model_dump() for f in findings],
                "retrieved_ku_ids": [c.id for c in eg_chunks],
                "retrieved_autocad_ids": [p.id for p, _ in ac_matches],
                "svg_diagram": ocr_solver.svg_diagram,
                "export_id": ocr_solver.export_id,
                "max_step": ocr_solver.max_step,
                "answer": ocr_header + ocr_solver.explanation_markdown,
                "images_prepared_count": len(images_for_llm),
            }

        answer = (
            f"Visual upload validated ({obs.media_type}, {obs.width}x{obs.height}px"
            f"{f', {obs.page_count} page(s)' if obs.page_count else ''}). "
        )
        source_mode = "deterministic_metadata_only"

        if service.provider_mode == "gemini" and hasattr(service.provider, "generate_multimodal"):
            prompt = (
                "You are EG Agent, a senior Engineering Graphics & AutoCAD assistant. Inspect the attached original image carefully.\n"
                "Rules:\n"
                "- Clearly distinguish **OBSERVED** visual facts, **OCR**, **INFERRED** interpretations, and **RETRIEVED** knowledge.\n"
                "- NEVER invent unreadable dimensions, hidden geometry, or exact measurements from screenshots.\n"
                "- If the drawing is incomplete or ambiguous, ask 1–2 focused clarification questions instead of guessing.\n"
                "Include (when relevant):\n"
                "1. Drawing type & what it represents\n"
                "2. Visible geometric features, views, readable dimensions & annotations\n"
                "3. Apparent construction method (completed vs missing elements)\n"
                "4. Possible mistakes & corrections (BIS SP 46-referenced educational guidance)\n"
                "5. Recommended next construction steps & AutoCAD command sequence\n\n"
                f"LOCAL OCR TEXT:\n{ocr_result.get('text', '')[:600]}\n\n"
                f"DETERMINISTIC CHECKS:\n{findings_txt}\n\n"
                f"RETRIEVED ENGINEERING GRAPHICS KNOWLEDGE (141-KU corpus):\n{eg_ctx}\n\n"
                f"RETRIEVED AUTOCAD PROCEDURES (80-procedure extension):\n{ac_ctx}\n\n"
                f"USER QUESTION: {clean_q}"
            )
            try:
                answer = service.provider.generate_multimodal(prompt, images_for_llm)
                source_mode = "live_gemini_multimodal_rag"
            except Exception as exc:
                ocr_note = f"\n\n**Local OCR Fallback Text:** {ocr_result['text'][:400]}" if ocr_result.get("text") else ""
                answer += f"Live Gemini vision call failed ({exc}). Please verify API key/quota.{ocr_note}"
                source_mode = "provider_error"
        else:
            ocr_note = f"\n\n**Local OCR Extracted Text:** {ocr_result['text'][:400]}" if ocr_result.get("text") else ""
            answer += (
                "Live Gemini vision reasoning is currently unavailable because the server is running in "
                f"'{service.provider_mode}' mode. Set EGAI_LLM_PROVIDER=gemini and EGAI_API_KEY for full multimodal reasoning.{ocr_note}"
            )

        return {
            "status": "ok" if source_mode != "provider_error" else "provider_error",
            "badge": "MODEL ASSISTED" if source_mode == "live_gemini_multimodal_rag" else ("PROVIDER ERROR" if source_mode == "provider_error" else "UNDETERMINED"),
            "filename": filename,
            "question_used": clean_q,
            "source": source_mode,
            "ocr": ocr_result,
            "observation": obs.model_dump(),
            "verification_findings": [f.model_dump() for f in findings],
            "retrieved_ku_ids": [c.id for c in eg_chunks],
            "retrieved_autocad_ids": [p.id for p, _ in ac_matches],
            "answer": answer,
            "images_prepared_count": len(images_for_llm),
        }

    return await run_in_threadpool(_run_multimodal_rag)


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


@router.post("/api/cad/analyze_brep")
async def api_cad_analyze_brep(file: UploadFile = File(...)) -> dict[str, Any]:
    """Exact OpenCASCADE B-Rep analysis for STEP/STP and IGES/IGS models (with SHA-256 caching)."""
    filename = _safe_filename(file.filename, "model.stp")
    lower = filename.lower()
    if lower.endswith((".step", ".stp")):
        fmt = "STEP"
    elif lower.endswith((".iges", ".igs")):
        fmt = "IGES"
    else:
        raise HTTPException(status_code=400, detail="Only .step/.stp/.iges/.igs files supported on analyze_brep.")
    data = await _read_upload_bounded(file)
    return await run_in_threadpool(analyze_cad_with_backend, data, filename, fmt, True)


@router.post("/api/cad/analyze_stl_advanced")
async def api_cad_analyze_stl_advanced(
    file: UploadFile = File(...),
    user_units: str = Form("UNITLESS_STL"),
) -> dict[str, Any]:
    """Advanced non-destructive STL mesh quality and topology diagnostics."""
    filename = _safe_filename(file.filename, "model.stl")
    if not filename.lower().endswith(".stl"):
        raise HTTPException(status_code=400, detail="Only .stl files supported.")
    data = await _read_upload_bounded(file)
    return await run_in_threadpool(analyze_stl_advanced, data, filename, user_units)


@router.post("/api/cad/project_svg")
async def api_cad_project_svg(
    file: UploadFile = File(...),
    view_name: str = Form("front"),
    include_hidden: bool = Form(True),
) -> dict[str, Any]:
    """Generate derived orthographic/isometric SVG projection with OpenCASCADE HLR."""
    filename = _safe_filename(file.filename, "model.stp")
    fmt = "IGES" if filename.lower().endswith((".iges", ".igs")) else "STEP"
    data = await _read_upload_bounded(file)
    return await run_in_threadpool(project_cad_to_2d, data, fmt, view_name, include_hidden)


@router.post("/api/cad/preview_mesh")
async def api_cad_preview_mesh(file: UploadFile = File(...)) -> dict[str, Any]:
    """Generate lightweight tessellated mesh JSON for browser Three.js visualization."""
    filename = _safe_filename(file.filename, "model.stp")
    fmt = "IGES" if filename.lower().endswith((".iges", ".igs")) else "STEP"
    data = await _read_upload_bounded(file)
    return await run_in_threadpool(tessellate_for_preview, data, fmt, 0.08)


@router.post("/api/cad/compare_spatial")
async def api_cad_compare_spatial(
    dxf_file: UploadFile = File(...),
    cad_3d_file: UploadFile = File(...),
    enable_scale_estimation: bool = Form(True),
    use_hlr_projections: bool = Form(True),
) -> dict[str, Any]:
    """Run 4-axis spatial drawing-CAD correspondence (shape, dimensional, orientation, topological)."""
    d_name = _safe_filename(dxf_file.filename, "drawing.dxf")
    m_name = _safe_filename(cad_3d_file.filename, "model.stp")
    d_bytes = await _read_upload_bounded(dxf_file)
    m_bytes = await _read_upload_bounded(cad_3d_file)
    fmt = "IGES" if m_name.lower().endswith((".iges", ".igs")) else "STEP"

    def _run() -> dict[str, Any]:
        c2 = analyze_dxf_bytes(d_bytes, filename=d_name)
        brep = analyze_cad_with_backend(m_bytes, m_name, fmt, True)
        from engineering_graphics_ai.representation.models import ThreeDRepresentation

        c3 = ThreeDRepresentation.model_validate(brep["representation"])
        proj_views: dict[str, list[list[float]]] = {}
        if use_hlr_projections and is_ocp_available():
            for vn in ("front", "top", "side"):
                pr = project_cad_to_2d(m_bytes, fmt, vn, include_hidden=False, max_edges=250)
                if pr.get("supported") and pr.get("visible_segments"):
                    proj_views[vn] = pr["visible_segments"]
        rep = compare_spatial_4axis(
            c2,
            c3,
            projected_views=proj_views or None,
            config=CorrespondenceConfig(
                variant="spatial_orientation",
                enable_scale_estimation=enable_scale_estimation,
            ),
        )
        return {
            "status": "ok",
            "backend": brep["backend"],
            "is_exact_kernel": brep["is_exact_kernel"],
            "correspondence": rep.model_dump(),
            "features_3d_count": len(brep.get("features", [])),
        }

    return await run_in_threadpool(_run)


@router.get("/api/cad/cache_stats")
async def api_cad_cache_stats() -> dict[str, Any]:
    return GLOBAL_CAD_CACHE.stats()


@router.get("/viewer", response_class=HTMLResponse)
async def viewer_page(request: Request) -> HTMLResponse:
    """Render the interactive Three.js 3D CAD and orthographic projection viewer."""
    return _render_template("viewer.html")


@router.get("/architecture", response_class=HTMLResponse)
async def architecture_page(request: Request) -> HTMLResponse:
    """Render the interactive system architecture block diagram."""
    return _render_template("architecture.html")
