"""Unified geometric drawing representation and multi-format exporter (SVG, PNG, PDF, DXF).

Supports layered drafting conventions and step-by-step construction playback via
``step_index`` on every primitive. All coordinates are generated deterministically
from solver math — never fabricated by an LLM.
"""

from __future__ import annotations

import io
import math
import uuid
from collections import OrderedDict
from threading import Lock
from typing import Any, Literal

from pydantic import BaseModel, Field

LayerName = Literal[
    "OUTLINE",
    "HIDDEN",
    "CENTER",
    "CONSTRUCTION",
    "DIMENSION",
    "HATCH",
    "REFERENCE",
    "LABEL",
]


class DrawingPrimitive(BaseModel):
    kind: Literal["line", "circle", "arc", "polyline", "text"]
    layer: LayerName = "OUTLINE"
    step_index: int = 1
    data: dict[str, Any]


class DrawingScene(BaseModel):
    """Complete layered, step-indexed engineering drawing scene."""

    title: str
    subtitle: str = ""
    width: float = 560.0
    height: float = 420.0
    units: str = "mm"
    projection_note: str = "First-angle educational diagram (not formal BIS/ISO certification)"
    max_step: int = 1
    primitives: list[DrawingPrimitive] = Field(default_factory=list)

    def line(
        self, x1: float, y1: float, x2: float, y2: float,
        layer: LayerName = "OUTLINE", step: int = 1,
    ) -> None:
        self.max_step = max(self.max_step, step)
        self.primitives.append(DrawingPrimitive(kind="line", layer=layer, step_index=step, data={"x1": round(x1, 3), "y1": round(y1, 3), "x2": round(x2, 3), "y2": round(y2, 3)}))

    def circle(self, cx: float, cy: float, r: float, layer: LayerName = "OUTLINE", step: int = 1) -> None:
        self.max_step = max(self.max_step, step)
        self.primitives.append(DrawingPrimitive(kind="circle", layer=layer, step_index=step, data={"cx": round(cx, 3), "cy": round(cy, 3), "r": round(r, 3)}))

    def polyline(self, pts: list[tuple[float, float]], closed: bool = False, layer: LayerName = "OUTLINE", step: int = 1) -> None:
        self.max_step = max(self.max_step, step)
        self.primitives.append(DrawingPrimitive(kind="polyline", layer=layer, step_index=step, data={"pts": [[round(x, 3), round(y, 3)] for x, y in pts], "closed": closed}))

    def text(self, x: float, y: float, label: str, layer: LayerName = "LABEL", step: int = 1, size: float = 11.0) -> None:
        self.max_step = max(self.max_step, step)
        self.primitives.append(DrawingPrimitive(kind="text", layer=layer, step_index=step, data={"x": round(x, 3), "y": round(y, 3), "text": label, "size": size}))


_LAYER_STYLE_SVG: dict[str, str] = {
    "OUTLINE": 'stroke="#00f0ff" stroke-width="2.4" fill="none"',
    "HIDDEN": 'stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5 3" fill="none"',
    "CENTER": 'stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="8 3 2 3" fill="none"',
    "CONSTRUCTION": 'stroke="#334155" stroke-width="1.0" stroke-dasharray="2 3" fill="none"',
    "DIMENSION": 'stroke="#a78bfa" stroke-width="1.2" fill="none"',
    "HATCH": 'stroke="#34d399" stroke-width="0.9" fill="none"',
    "REFERENCE": 'stroke="#e2e8f0" stroke-width="2.0" fill="none"',
    "LABEL": 'fill="#e2e8f0" stroke="none"',
}

_LAYER_COLOR_DXF: dict[str, tuple[int, str]] = {
    "OUTLINE": (7, "CONTINUOUS"),
    "HIDDEN": (8, "DASHED"),
    "CENTER": (2, "CENTER"),
    "CONSTRUCTION": (252, "DOT"),
    "DIMENSION": (6, "CONTINUOUS"),
    "HATCH": (3, "CONTINUOUS"),
    "REFERENCE": (7, "CONTINUOUS"),
    "LABEL": (7, "CONTINUOUS"),
}


def export_svg(scene: DrawingScene, up_to_step: int | None = None, show_dimensions: bool = True) -> str:
    """Render a DrawingScene as an interactive step-tagged SVG."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {scene.width:.0f} {scene.height:.0f}" '
        f'data-max-step="{scene.max_step}" class="eg-drawing-svg" '
        f'style="width:100%;max-width:{scene.width:.0f}px;background:#07101f;border:1px solid rgba(0,240,255,0.32);border-radius:8px;font-family:JetBrains Mono,monospace;">',
        f'<text x="16" y="22" fill="#38bdf8" font-size="12" font-weight="bold">{_esc(scene.title)}</text>',
    ]
    if scene.subtitle:
        parts.append(f'<text x="16" y="38" fill="#94a3b8" font-size="10">{_esc(scene.subtitle)}</text>')

    for p in scene.primitives:
        if up_to_step is not None and p.step_index > up_to_step:
            continue
        if not show_dimensions and p.layer == "DIMENSION":
            continue
        style = _LAYER_STYLE_SVG.get(p.layer, _LAYER_STYLE_SVG["OUTLINE"])
        attrs = f'data-step="{p.step_index}" data-layer="{p.layer}"'
        d = p.data
        if p.kind == "line":
            parts.append(f'<line {attrs} x1="{d["x1"]}" y1="{d["y1"]}" x2="{d["x2"]}" y2="{d["y2"]}" {style}/>')
        elif p.kind == "circle":
            parts.append(f'<circle {attrs} cx="{d["cx"]}" cy="{d["cy"]}" r="{d["r"]}" {style}/>')
        elif p.kind == "polyline":
            pts = " ".join(f'{x},{y}' for x, y in d["pts"])
            tag = "polygon" if d.get("closed") else "polyline"
            parts.append(f'<{tag} {attrs} points="{pts}" {style}/>')
        elif p.kind == "text":
            parts.append(f'<text {attrs} x="{d["x"]}" y="{d["y"]}" font-size="{d.get("size", 11)}" {style}>{_esc(str(d["text"]))}</text>')

    parts.append(f'<text x="16" y="{scene.height - 10:.0f}" fill="#64748b" font-size="9">{_esc(scene.projection_note)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def export_dxf(scene: DrawingScene) -> bytes:
    """Export a DrawingScene to editable AutoCAD-compatible R2010 ASCII DXF bytes."""
    import ezdxf

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4  # mm
    for lt_name, pattern in (("DASHED", [6.0, 4.0, -2.0]), ("CENTER", [12.0, 8.0, -2.0, 1.0, -2.0]), ("DOT", [2.0, 0.5, -1.5])):
        if lt_name not in doc.linetypes:
            try:
                doc.linetypes.add(lt_name, pattern=pattern)
            except Exception:
                pass
    for lname, (color, lt) in _LAYER_COLOR_DXF.items():
        if lname not in doc.layers:
            doc.layers.add(lname, color=color, linetype=lt if lt in doc.linetypes else "CONTINUOUS")

    msp = doc.modelspace()
    h = scene.height
    for p in scene.primitives:
        d = p.data
        la = p.layer
        if p.kind == "line":
            msp.add_line((d["x1"], h - d["y1"]), (d["x2"], h - d["y2"]), dxfattribs={"layer": la})
        elif p.kind == "circle":
            msp.add_circle((d["cx"], h - d["cy"]), radius=d["r"], dxfattribs={"layer": la})
        elif p.kind == "polyline":
            pts = [(x, h - y) for x, y in d["pts"]]
            msp.add_lwpolyline(pts, close=bool(d.get("closed")), dxfattribs={"layer": la})
        elif p.kind == "text":
            msp.add_text(str(d["text"]), dxfattribs={"layer": la, "height": max(2.5, d.get("size", 11) * 0.4)}).set_placement((d["x"], h - d["y"]))

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def export_pdf(scene: DrawingScene) -> bytes:
    """Export a DrawingScene to a crisp vector PDF sheet using PyMuPDF."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=scene.width, height=scene.height)
    # Dark header band + white printable technical drawing sheet
    page.draw_rect(pymupdf.Rect(10, 10, scene.width - 10, scene.height - 10), color=(0.1, 0.2, 0.35), width=1.2)
    page.insert_text((18, 28), scene.title, fontsize=11, color=(0.05, 0.15, 0.35))
    if scene.subtitle:
        page.insert_text((18, 42), scene.subtitle, fontsize=8.5, color=(0.3, 0.35, 0.45))

    color_map = {
        "OUTLINE": (0.0, 0.15, 0.45),
        "HIDDEN": (0.45, 0.45, 0.5),
        "CENTER": (0.75, 0.45, 0.0),
        "CONSTRUCTION": (0.7, 0.72, 0.75),
        "DIMENSION": (0.4, 0.15, 0.65),
        "HATCH": (0.05, 0.55, 0.35),
        "REFERENCE": (0.0, 0.0, 0.0),
    }
    for p in scene.primitives:
        d = p.data
        col = color_map.get(p.layer, (0.0, 0.0, 0.0))
        w = 1.6 if p.layer in ("OUTLINE", "REFERENCE") else 0.7
        dash = "[4 3] 0" if p.layer == "HIDDEN" else ("[6 2 1 2] 0" if p.layer == "CENTER" else None)
        if p.kind == "line":
            page.draw_line((d["x1"], d["y1"]), (d["x2"], d["y2"]), color=col, width=w, dashes=dash)
        elif p.kind == "circle":
            page.draw_circle((d["cx"], d["cy"]), d["r"], color=col, width=w, dashes=dash)
        elif p.kind == "polyline":
            pts = [(x, y) for x, y in d["pts"]]
            if d.get("closed") and len(pts) > 2:
                pts.append(pts[0])
            for i in range(len(pts) - 1):
                page.draw_line(pts[i], pts[i + 1], color=col, width=w, dashes=dash)
        elif p.kind == "text":
            page.insert_text((d["x"], d["y"]), str(d["text"]), fontsize=max(6.5, d.get("size", 10) * 0.8), color=(0.05, 0.1, 0.2))

    page.insert_text((18, scene.height - 14), scene.projection_note, fontsize=7, color=(0.4, 0.45, 0.5))
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def export_png(scene: DrawingScene, dpi: int = 180) -> bytes:
    """Render a DrawingScene to a high-resolution PNG via PyMuPDF."""
    import pymupdf

    pdf_bytes = export_pdf(scene)
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        pix = doc[0].get_pixmap(dpi=dpi)
        return pix.tobytes("png")
    finally:
        doc.close()


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class SceneStore:
    """Thread-safe bounded in-memory store for downloadable SVG/PNG/PDF/DXF scenes."""

    def __init__(self, max_items: int = 48) -> None:
        self._max = max_items
        self._store: OrderedDict[str, DrawingScene] = OrderedDict()
        self._lock = Lock()

    def put(self, scene: DrawingScene) -> str:
        eid = uuid.uuid4().hex[:12]
        with self._lock:
            self._store[eid] = scene
            self._store.move_to_end(eid)
            while len(self._store) > self._max:
                self._store.popitem(last=False)
        return eid

    def get(self, export_id: str) -> DrawingScene | None:
        with self._lock:
            return self._store.get(export_id)


GLOBAL_SCENE_STORE = SceneStore(max_items=48)
