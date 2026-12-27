"""Tool-driven EG Agent v3.0 orchestration layer with structured execution reports."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from engineering_graphics_ai.knowledge_autocad import (
    format_autocad_context,
    is_autocad_query,
    retrieve_autocad_procedures,
)
from engineering_graphics_ai.solver.library import solve_v3


class ToolExecutionStep(BaseModel):
    tool_name: str
    status: str
    latency_ms: float
    summary: str


class AgentResponse(BaseModel):
    answer: str
    status: str = "ok"
    badge: str = "RETRIEVAL GROUNDED"
    source: str = "hybrid_rag"
    problem_family: str = "theory"
    svg_diagram: str | None = None
    export_id: str | None = None
    max_step: int = 1
    tool_trace: list[ToolExecutionStep] = Field(default_factory=list)
    autocad_commands: list[str] = Field(default_factory=list)


def run_eg_agent(query: str, ai_service: Any) -> AgentResponse:
    """Execute bounded tool-driven EG Agent workflow:
    1. Deterministic v3.0 solver library (takes strict precedence over LLM math)
    2. AutoCAD 80-procedure extension
    3. Hybrid Precision RAG (141 KUs) + Gemini explanation
    """
    trace: list[ToolExecutionStep] = []
    clean_q = query.strip()

    # Step 1: Deterministic 9-family solver registry
    t0 = time.perf_counter()
    sres = solve_v3(clean_q)
    dt_solver = (time.perf_counter() - t0) * 1000.0
    trace.append(ToolExecutionStep(
        tool_name="solver_library_v3",
        status="matched" if sres.matched else "skipped",
        latency_ms=round(dt_solver, 2),
        summary=f"family={sres.family}, incomplete={sres.is_incomplete}" if sres.matched else "Not a supported deterministic numerical problem.",
    ))
    if sres.matched:
        return AgentResponse(
            answer=sres.explanation_markdown,
            status="ok",
            badge="VERIFIED SOLVER" if not sres.is_incomplete else "UNDETERMINED",
            source="deterministic_solver_v3",
            problem_family=sres.family,
            svg_diagram=sres.svg_diagram,
            export_id=sres.export_id,
            max_step=sres.max_step,
            tool_trace=trace,
            autocad_commands=sres.autocad_commands,
        )

    # Step 2: Existing AIService (handles domain guard, AutoCAD 80-proc extension, Hybrid Precision RAG + Gemini)
    t1 = time.perf_counter()
    base = ai_service.answer_question(clean_q)
    dt_rag = (time.perf_counter() - t1) * 1000.0
    st = base.get("status", "ok")
    src = base.get("source", "live_rag")
    is_err = st in ("error", "provider_error", "rate_limited", "configuration_error")
    badge = (
        "PROVIDER ERROR"
        if is_err
        else ("RETRIEVAL GROUNDED" if src in ("live_rag", "autocad_extension_rag", "autocad_extension_direct") else "UNDETERMINED")
    )
    trace.append(ToolExecutionStep(
        tool_name="autocad_extension" if is_autocad_query(clean_q) else "hybrid_precision_rag",
        status=st,
        latency_ms=round(dt_rag, 2),
        summary=f"source={src}, status={st}",
    ))
    return AgentResponse(
        answer=base.get("answer", ""),
        status=st,
        badge=badge,
        source=src,
        problem_family="autocad" if is_autocad_query(clean_q) else "theory",
        svg_diagram=base.get("svg_diagram"),
        tool_trace=trace,
    )
