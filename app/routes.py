"""FastAPI routing definitions for the Engineering Graphics AI Web Application."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.service import get_ai_service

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


@router.post("/api/chat", response_model=ChatResponse)
async def api_chat(payload: ChatRequest) -> dict[str, Any]:
    """Execute grounded question answering through the production RAG pipeline."""
    service = get_ai_service()
    result = service.answer_question(payload.question)
    return {
        "answer": result["answer"],
        "status": result.get("status", "ok"),
    }


@router.get("/api/health")
async def api_health() -> dict[str, Any]:
    """Return system status and high-level safe diagnostic metadata."""
    return {
        "status": "online",
        "system_name": "Engineering Graphics AI (EG-AI)",
        "subsystem": "EG-AI CORE v1.0",
        "knowledge_units_indexed": 141,
        "retrieval_pipeline": "Hybrid Vector + Neural Cross-Encoder Reranker + HP/VP Precision Signals",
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
