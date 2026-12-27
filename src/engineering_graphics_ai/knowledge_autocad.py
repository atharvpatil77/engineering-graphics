"""Versioned AutoCAD procedural knowledge extension loader and retriever.

Kept strictly separate from the original 141-KU Engineering Graphics corpus so
the historical 98-question benchmark remains cleanly identifiable.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_AUTOCAD_PATH = Path("data/knowledge_extensions/autocad/procedures.jsonl")

_WORD_RE = re.compile(r"[a-z0-9_/-]+")


class AutoCADProcedure(BaseModel):
    id: str
    command: str
    category: str
    title: str
    prerequisites: list[str] = Field(default_factory=list)
    commands: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    expected_outcome: str
    units: str = "mm"
    common_errors: list[str] = Field(default_factory=list)
    source: str


def load_autocad_procedures(path: Path | None = None) -> list[AutoCADProcedure]:
    """Load the versioned AutoCAD procedural corpus from JSONL."""
    target = path or (Path(__file__).resolve().parents[2] / DEFAULT_AUTOCAD_PATH)
    if not target.is_file():
        return []
    records: list[AutoCADProcedure] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            records.append(AutoCADProcedure.model_validate(json.loads(s)))
    return records


def is_autocad_query(query: str) -> bool:
    q = query.lower()
    keywords = (
        "autocad", "cad command", "pline", "polyline", "offset", "trim", "extend",
        "fillet", "chamfer", "mirror", "array", "arraypolar", "arrayrect", "osnap",
        "layer", "ltscale", "extrude", "revolve", "subtract", "union", "presspull",
        "mview", "pagesetup", "isodraft", "dimlinear", "dimstyle", "dimdiameter",
        "dxf", "dwg", "acadiso", "overkill", "flatten", "audit", "hatc", "plot",
    )
    return any(k in q for k in keywords)


def retrieve_autocad_procedures(
    query: str,
    top_k: int = 3,
    procedures: list[AutoCADProcedure] | None = None,
) -> list[tuple[AutoCADProcedure, float]]:
    """Lexical/command-aware retrieval over the AutoCAD procedural corpus."""
    corpus = procedures if procedures is not None else load_autocad_procedures()
    q_tokens = set(_WORD_RE.findall(query.lower()))
    if not q_tokens or not corpus:
        return []

    scored: list[tuple[AutoCADProcedure, float]] = []
    for proc in corpus:
        cmd_tokens = {c.lower() for c in proc.commands} | set(_WORD_RE.findall(proc.command.lower()))
        title_tokens = set(_WORD_RE.findall(proc.title.lower()))
        body_text = " ".join(proc.steps + proc.common_errors + [proc.expected_outcome, proc.category])
        body_tokens = set(_WORD_RE.findall(body_text.lower()))

        cmd_hits = len(q_tokens & cmd_tokens)
        title_hits = len(q_tokens & title_tokens)
        body_hits = len(q_tokens & body_tokens)
        score = cmd_hits * 3.0 + title_hits * 1.5 + body_hits * 0.25
        if score > 0:
            scored.append((proc, round(score, 4)))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]


def format_autocad_context(matches: list[tuple[AutoCADProcedure, float]]) -> str:
    """Format retrieved AutoCAD procedures into concise grounded context."""
    blocks: list[str] = []
    for proc, _ in matches:
        steps_str = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(proc.steps))
        errors_str = "; ".join(proc.common_errors)
        blocks.append(
            f"[{proc.id}] {proc.title} (Commands: {', '.join(proc.commands)})\n"
            f"Prerequisites: {'; '.join(proc.prerequisites)}\n"
            f"Steps:\n{steps_str}\n"
            f"Expected Outcome: {proc.expected_outcome}\n"
            f"Common Errors: {errors_str}\n"
            f"Source: {proc.source}"
        )
    return "\n\n".join(blocks)
