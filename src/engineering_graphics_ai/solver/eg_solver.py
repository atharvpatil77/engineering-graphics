"""Deterministic Engineering Graphics numerical solver & analytical SVG generator.

Supports:
  - Straight line projection (midpoint-based & inclination-based) with BOTH valid
    trace orientations explicitly computed (HT / VT ambiguity never hidden).
  - Incomplete numerical parameter detection (lists missing inputs clearly).
  - Point projection & quadrant identification.
  - Isometric scale calculations.
  - Representative Fraction (RF) engineering scale calculations.
"""

from __future__ import annotations

import math
import re
from typing import Any

from pydantic import BaseModel, Field


class SolverResult(BaseModel):
    """Structured result from the deterministic Engineering Graphics solver."""

    matched: bool = False
    problem_type: str = "NONE"
    is_incomplete: bool = False
    missing_parameters: list[str] = Field(default_factory=list)
    given: dict[str, Any] = Field(default_factory=dict)
    results: dict[str, Any] = Field(default_factory=dict)
    ambiguity_notes: list[str] = Field(default_factory=list)
    explanation_markdown: str = ""
    svg_diagram: str | None = None
    autocad_commands: list[str] = Field(default_factory=list)


_NUM = r"(\d+(?:\.\d+)?)"


def _extract_first(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def is_numerical_eg_query(query: str) -> bool:
    """Detect whether a query is a numerical Engineering Graphics calculation problem."""
    q = query.lower()
    has_num = bool(re.search(r"\d", q))
    if not has_num:
        return False
    markers = (
        "midpoint", "mid point", "true length", "inclined at", "straight line",
        "horizontal trace", "vertical trace", "isometric length", "isometric scale",
        "representative fraction", "above hp", "below hp", "in front of vp", "behind vp",
        "front view", "top view", "distance from hp", "distance from vp",
        "measures", "mm", "deg", "°",
    )
    hits = sum(1 for m in markers if m in q)
    return hits >= 2


def solve_eg_problem(query: str) -> SolverResult:
    """Attempt deterministic solution of supported Engineering Graphics numerical problems."""
    q = query.strip()
    ql = q.lower()

    if not is_numerical_eg_query(q):
        return SolverResult(matched=False)

    # 1. Isometric scale calculation
    if "isometric" in ql and ("length" in ql or "scale" in ql):
        val = _extract_first(rf"{_NUM}\s*(?:mm|cm|m)\b", ql)
        if val is not None and ("true" in ql or "calculate" in ql or "find" in ql or "convert" in ql):
            iso_len = val * math.sqrt(2.0 / 3.0)
            md = (
                "### Verified Isometric Scale Calculation\n"
                f"- **Given True Length:** `{val:.4f} mm`\n"
                "- **Formula:** `Isometric Length = True Length × (cos 45° / cos 30°) = True Length × √(2/3) ≈ 0.8165 × True Length`\n"
                f"- **Final Answer:** **`{iso_len:.4f} mm`**\n\n"
                "*Note: Calculated deterministically (Python math), not estimated by an LLM.*"
            )
            return SolverResult(
                matched=True,
                problem_type="isometric_scale",
                given={"true_length_mm": val},
                results={"isometric_length_mm": round(iso_len, 4), "ratio": round(math.sqrt(2.0 / 3.0), 6)},
                explanation_markdown=md,
                autocad_commands=["ISODRAFT", "SCALE (factor 0.8165)", "ELLIPSE -> Isocircle"],
            )

    # 2. Straight line projection (midpoint or inclined line)
    if any(k in ql for k in ("line", "midpoint", "mid point", "trace", "inclined")):
        y_m = _extract_first(rf"{_NUM}\s*(?:mm)?\s*above\s*(?:the\s*)?(?:horizontal plane|\(hp\)|hp)", ql)
        y_below = _extract_first(rf"{_NUM}\s*(?:mm)?\s*below\s*(?:the\s*)?(?:horizontal plane|\(hp\)|hp)", ql)
        if y_m is None and y_below is not None:
            y_m = -y_below

        d_m = _extract_first(rf"{_NUM}\s*(?:mm)?\s*in\s*front\s*of\s*(?:the\s*)?(?:vertical plane|\(vp\)|vp)", ql)
        d_behind = _extract_first(rf"{_NUM}\s*(?:mm)?\s*behind\s*(?:the\s*)?(?:vertical plane|\(vp\)|vp)", ql)
        if d_m is None and d_behind is not None:
            d_m = -d_behind

        tl = (
            _extract_first(rf"measures\s*{_NUM}\s*mm", ql)
            or _extract_first(rf"length\s*(?:is|of|=)?\s*{_NUM}\s*mm", ql)
            or _extract_first(rf"{_NUM}\s*mm\s*(?:long|in length|true length)", ql)
            or _extract_first(rf"true\s*length\s*(?:is|of|=)?\s*{_NUM}", ql)
        )
        theta = _extract_first(rf"{_NUM}\s*(?:°|deg|degrees?)\s*(?:to|with)\s*(?:the\s*)?(?:horizontal plane|\(hp\)|hp)", ql)
        phi = _extract_first(rf"{_NUM}\s*(?:°|deg|degrees?)\s*(?:to|with)\s*(?:the\s*)?(?:vertical plane|\(vp\)|vp)", ql)

        missing = []
        if tl is None:
            missing.append("True length (TL in mm)")
        if theta is None:
            missing.append("Inclination to HP (θ in degrees)")
        if phi is None:
            missing.append("Inclination to VP (φ in degrees)")
        if y_m is None:
            missing.append("Reference/midpoint height above or below HP (mm)")
        if d_m is None:
            missing.append("Reference/midpoint distance in front of or behind VP (mm)")

        if missing and (tl is not None or theta is not None or phi is not None):
            return SolverResult(
                matched=True,
                problem_type="line_projection_incomplete",
                is_incomplete=True,
                missing_parameters=missing,
                given={"true_length_mm": tl, "theta_hp_deg": theta, "phi_vp_deg": phi, "mid_height_hp_mm": y_m, "mid_dist_vp_mm": d_m},
                explanation_markdown=(
                    "### Incomplete Straight-Line Projection Problem\n"
                    "To compute exact Front View length, Top View length, endpoint coordinates, and traces (HT/VT), please supply the missing parameter(s):\n"
                    + "\n".join(f"- **{m}**" for m in missing)
                ),
            )

        if tl is not None and theta is not None and phi is not None and y_m is not None and d_m is not None:
            return _solve_midpoint_line(tl=tl, theta_deg=theta, phi_deg=phi, y_m=y_m, d_m=d_m)

    # 3. Point projection quadrant determination
    if "point" in ql and ("hp" in ql or "vp" in ql):
        above = _extract_first(rf"{_NUM}\s*(?:mm)?\s*above\s*(?:the\s*)?hp", ql)
        below = _extract_first(rf"{_NUM}\s*(?:mm)?\s*below\s*(?:the\s*)?hp", ql)
        front = _extract_first(rf"{_NUM}\s*(?:mm)?\s*in\s*front\s*of\s*(?:the\s*)?vp", ql)
        behind = _extract_first(rf"{_NUM}\s*(?:mm)?\s*behind\s*(?:the\s*)?vp", ql)
        if (above is not None or below is not None) and (front is not None or behind is not None):
            z = above if above is not None else -(below or 0.0)
            y = front if front is not None else -(behind or 0.0)
            if z >= 0 and y >= 0:
                quad = "First Quadrant"
                pos = f"Front view **{z:.2f} mm above XY**, Top view **{y:.2f} mm below XY**."
            elif z >= 0 and y < 0:
                quad = "Second Quadrant"
                pos = f"Front view **{z:.2f} mm above XY**, Top view **{abs(y):.2f} mm above XY**."
            elif z < 0 and y < 0:
                quad = "Third Quadrant"
                pos = f"Front view **{abs(z):.2f} mm below XY**, Top view **{abs(y):.2f} mm above XY**."
            else:
                quad = "Fourth Quadrant"
                pos = f"Front view **{abs(z):.2f} mm below XY**, Top view **{y:.2f} mm below XY**."
            return SolverResult(
                matched=True,
                problem_type="point_projection",
                given={"height_hp_mm": z, "dist_vp_mm": y},
                results={"quadrant": quad},
                explanation_markdown=f"### Verified Point Projection\n- **Quadrant:** {quad}\n- **Projection:** {pos}",
                autocad_commands=["LINE (XY reference)", "OFFSET", "POINT", "TEXT"],
            )

    return SolverResult(matched=False)


def _solve_midpoint_line(tl: float, theta_deg: float, phi_deg: float, y_m: float, d_m: float) -> SolverResult:
    if theta_deg + phi_deg > 90.0 + 1e-6:
        return SolverResult(
            matched=True,
            problem_type="line_projection_invalid",
            is_incomplete=True,
            explanation_markdown=(
                f"### Geometrically Impossible Inclinations\n"
                f"The sum `θ + φ = {theta_deg}° + {phi_deg}° = {theta_deg + phi_deg}°` exceeds `90°`. "
                "For any straight line in 3D Euclidean space, `θ + φ ≤ 90°`."
            ),
        )

    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)

    dz = tl * math.sin(th)            # Difference in endpoint heights (above HP)
    dy = tl * math.sin(ph)            # Difference in endpoint distances (in front of VP)
    fv_len = tl * math.cos(ph)        # Front-view apparent length
    tv_len = tl * math.cos(th)        # Top-view apparent length
    dx_sq = max(0.0, tl * tl - dz * dz - dy * dy)
    dx = math.sqrt(dx_sq)             # Horizontal span along XY

    # Endpoint distances (assuming midpoint M)
    z_a = y_m - dz / 2.0
    z_b = y_m + dz / 2.0
    d_a = d_m - dy / 2.0
    d_b = d_m + dy / 2.0

    # Orientation 1: height (z) and distance in front of VP (d) increase TOGETHER
    #   z(t) = y_m + t * dz, d(t) = d_m + t * dy
    #   HT: z=0 => t = -y_m/dz => d_HT = d_m - y_m*(dy/dz)
    #   VT: d=0 => t = -d_m/dy => z_VT = y_m - d_m*(dz/dy)
    ht_o1 = d_m - y_m * (dy / dz) if abs(dz) > 1e-9 else None
    vt_o1 = y_m - d_m * (dz / dy) if abs(dy) > 1e-9 else None

    # Orientation 2: opposite relative orientation (z increases while d decreases)
    ht_o2 = d_m + y_m * (dy / dz) if abs(dz) > 1e-9 else None
    vt_o2 = y_m + d_m * (dz / dy) if abs(dy) > 1e-9 else None

    def _fmt_vp(val: float | None) -> str:
        if val is None:
            return "Parallel to HP (no finite HT)"
        return f"{val:.4f} mm in front of VP" if val >= 0 else f"{abs(val):.4f} mm behind VP"

    def _fmt_hp(val: float | None) -> str:
        if val is None:
            return "Parallel to VP (no finite VT)"
        return f"{val:.4f} mm above HP" if val >= 0 else f"{abs(val):.4f} mm below HP"

    svg = _build_line_projection_svg(
        dx=dx, z_a=z_a, z_b=z_b, d_a=d_a, d_b=d_b,
        y_m=y_m, d_m=d_m, ht_o1=ht_o1, vt_o1=vt_o1,
        tl=tl, theta_deg=theta_deg, phi_deg=phi_deg,
    )

    md = f"""### Verified Straight-Line Projection Solution (Deterministic Solver)

**Given Data:**
- True Length `TL` = **{tl:.4f} mm**
- Inclination to HP `θ` = **{theta_deg}°**
- Inclination to VP `φ` = **{phi_deg}°**
- Midpoint `M`: **{y_m:.4f} mm above HP**, **{d_m:.4f} mm in front of VP**

**Formulas & Step-by-Step Calculations:**
1. **Front-View Length (`FV`):** `TL × cos(φ) = {tl} × cos({phi_deg}°) =` **`{fv_len:.4f} mm`**
2. **Top-View Length (`TV`):** `TL × cos(θ) = {tl} × cos({theta_deg}°) =` **`{tv_len:.4f} mm`**
3. **Height Difference (`Δz`):** `TL × sin(θ) = {tl} × sin({theta_deg}°) =` **`{dz:.4f} mm`**
4. **VP Distance Difference (`Δy`):** `TL × sin(φ) = {tl} × sin({phi_deg}°) =` **`{dy:.4f} mm`**
5. **XY Span (`Δx`):** `√(TL² − Δz² − Δy²) = √({tl*tl:.2f} − {dz*dz:.2f} − {dy*dy:.2f}) =` **`{dx:.4f} mm`**
6. **Endpoint Heights from HP:** `z_A = {y_m} − {dz/2:.4f} =` **`{z_a:.4f} mm`**, `z_B = {y_m} + {dz/2:.4f} =` **`{z_b:.4f} mm`**
7. **Endpoint Distances in Front of VP:** `d_A = {d_m} − {dy/2:.4f} =` **`{d_a:.4f} mm`**, `d_B = {d_m} + {dy/2:.4f} =` **`{d_b:.4f} mm`**

**Trace Positions (BOTH Valid Relative Orientations — Ambiguity Flagged):**
- **Orientation 1 (height above HP and distance in front of VP increase together):**
  - **HT:** **`{_fmt_vp(ht_o1)}`** (from XY line)
  - **VT:** **`{_fmt_hp(vt_o1)}`** (from XY line)
- **Orientation 2 (height increases while distance in front of VP decreases):**
  - **HT:** **`{_fmt_vp(ht_o2)}`** (from XY line)
  - **VT:** **`{_fmt_hp(vt_o2)}`** (from XY line)

**Construction Procedure (First-Angle Projection):**
1. Draw the horizontal reference line **XY** and mark midpoint projections **m'** (`{y_m:.2f} mm` above XY) and **m** (`{d_m:.2f} mm` below XY) on a vertical projector.
2. Draw loci of ends **A** and **B**: horizontal lines at `{z_a:.2f} mm` and `{z_b:.2f} mm` above XY (Front View), and `{d_a:.2f} mm` and `{d_b:.2f} mm` below XY (Top View).
3. Through **m'**, draw half-length `{fv_len/2:.2f} mm` each way to meet the upper and lower height loci (locating **a'** and **b'**).
4. Project vertically to the Top View loci to locate **a** and **b**, confirming **TV length = `{tv_len:.2f} mm`** and XY span **`Δx = {dx:.2f} mm`**.
5. Extend **a'b'** to meet XY at **h'**, drop vertically to extended **ab** to locate **HT**. Extend **ab** to meet XY at **v**, project vertically to extended **a'b'** to locate **VT**.

*AutoCAD Commands:* `LINE`, `OFFSET`, `CIRCLE` (arcs for apparent lengths), `XLINE` (projectors), `TRIM`, `DIMLINEAR`, `TEXT`.

*Note: All numerical values and the SVG diagram below were computed deterministically with Python trigonometry, not generated by an LLM. Both relative orientations are valid unless the problem specifies which end is nearer VP.*"""

    return SolverResult(
        matched=True,
        problem_type="line_projection_midpoint",
        given={
            "true_length_mm": tl,
            "theta_hp_deg": theta_deg,
            "phi_vp_deg": phi_deg,
            "mid_height_hp_mm": y_m,
            "mid_dist_vp_mm": d_m,
        },
        results={
            "true_length_mm": round(tl, 4),
            "front_view_length_mm": round(fv_len, 4),
            "top_view_length_mm": round(tv_len, 4),
            "delta_z_height_mm": round(dz, 4),
            "delta_y_vp_mm": round(dy, 4),
            "delta_x_xy_mm": round(dx, 4),
            "endpoint_heights_hp_mm": [round(z_a, 4), round(z_b, 4)],
            "endpoint_dists_vp_mm": [round(d_a, 4), round(d_b, 4)],
            "orientation_1_ht_signed_mm": round(ht_o1, 4) if ht_o1 is not None else None,
            "orientation_1_vt_signed_mm": round(vt_o1, 4) if vt_o1 is not None else None,
            "orientation_2_ht_signed_mm": round(ht_o2, 4) if ht_o2 is not None else None,
            "orientation_2_vt_signed_mm": round(vt_o2, 4) if vt_o2 is not None else None,
        },
        ambiguity_notes=[
            "The problem does not specify whether height above HP and distance in front of VP increase in the same direction (Orientation 1) or opposite directions (Orientation 2). Both valid trace pairs (HT, VT) are reported."
        ],
        explanation_markdown=md,
        svg_diagram=svg,
        autocad_commands=["LINE", "OFFSET", "CIRCLE", "XLINE", "TRIM", "DIMLINEAR", "TEXT"],
    )


def _build_line_projection_svg(
    *,
    dx: float,
    z_a: float,
    z_b: float,
    d_a: float,
    d_b: float,
    y_m: float,
    d_m: float,
    ht_o1: float | None,
    vt_o1: float | None,
    tl: float,
    theta_deg: float,
    phi_deg: float,
) -> str:
    """Generate a mathematically accurate orthographic projection SVG (Orientation 1 shown)."""
    # Scale mm -> SVG px
    scale = 2.0
    xy_y = 220.0
    x_m = 260.0
    x_a = x_m - (dx / 2.0) * scale
    x_b = x_m + (dx / 2.0) * scale

    # First-angle projection: above HP -> above XY (smaller SVG y); in front of VP -> below XY (larger SVG y)
    fv_ya = xy_y - z_a * scale
    fv_yb = xy_y - z_b * scale
    fv_ym = xy_y - y_m * scale

    tv_ya = xy_y + d_a * scale
    tv_yb = xy_y + d_b * scale
    tv_ym = xy_y + d_m * scale

    # Loci + traces
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 430" '
        f'style="width:100%;max-width:540px;background:#07101f;border:1px solid rgba(0,240,255,0.3);border-radius:8px;font-family:JetBrains Mono,monospace;font-size:11px;">'
        f'<text x="16" y="22" fill="#38bdf8" font-weight="bold">ANALYTICAL PROJECTION DIAGRAM (Orientation 1 • TL={tl:.0f}mm, θ={theta_deg}°, φ={phi_deg}°)</text>'
        # XY reference line
        f'<line x1="25" y1="{xy_y}" x2="515" y2="{xy_y}" stroke="#e2e8f0" stroke-width="2"/>'
        f'<text x="14" y="{xy_y+4}" fill="#e2e8f0" font-weight="bold">X</text>'
        f'<text x="520" y="{xy_y+4}" fill="#e2e8f0" font-weight="bold">Y</text>'
        # Projectors
        f'<line x1="{x_a:.1f}" y1="{fv_ya:.1f}" x2="{x_a:.1f}" y2="{tv_ya:.1f}" stroke="#475569" stroke-dasharray="4 3"/>'
        f'<line x1="{x_m:.1f}" y1="{fv_ym:.1f}" x2="{x_m:.1f}" y2="{tv_ym:.1f}" stroke="#64748b" stroke-dasharray="3 3"/>'
        f'<line x1="{x_b:.1f}" y1="{fv_yb:.1f}" x2="{x_b:.1f}" y2="{tv_yb:.1f}" stroke="#475569" stroke-dasharray="4 3"/>'
        # Loci lines
        f'<line x1="60" y1="{fv_ya:.1f}" x2="480" y2="{fv_ya:.1f}" stroke="#1e3a5f" stroke-dasharray="2 3"/>'
        f'<line x1="60" y1="{fv_yb:.1f}" x2="480" y2="{fv_yb:.1f}" stroke="#1e3a5f" stroke-dasharray="2 3"/>'
        f'<line x1="60" y1="{tv_ya:.1f}" x2="480" y2="{tv_ya:.1f}" stroke="#1e3a5f" stroke-dasharray="2 3"/>'
        f'<line x1="60" y1="{tv_yb:.1f}" x2="480" y2="{tv_yb:.1f}" stroke="#1e3a5f" stroke-dasharray="2 3"/>'
        # Front View a'b'
        f'<line x1="{x_a:.1f}" y1="{fv_ya:.1f}" x2="{x_b:.1f}" y2="{fv_yb:.1f}" stroke="#00f0ff" stroke-width="3"/>'
        f'<circle cx="{x_a:.1f}" cy="{fv_ya:.1f}" r="4" fill="#00f0ff"/><text x="{x_a-18:.1f}" y="{fv_ya-6:.1f}" fill="#00f0ff">a\'</text>'
        f'<circle cx="{x_m:.1f}" cy="{fv_ym:.1f}" r="3.5" fill="#f59e0b"/><text x="{x_m+6:.1f}" y="{fv_ym-4:.1f}" fill="#f59e0b">m\' ({y_m:.0f}mm)</text>'
        f'<circle cx="{x_b:.1f}" cy="{fv_yb:.1f}" r="4" fill="#00f0ff"/><text x="{x_b+6:.1f}" y="{fv_yb-4:.1f}" fill="#00f0ff">b\'</text>'
        # Top View ab
        f'<line x1="{x_a:.1f}" y1="{tv_ya:.1f}" x2="{x_b:.1f}" y2="{tv_yb:.1f}" stroke="#34d399" stroke-width="3"/>'
        f'<circle cx="{x_a:.1f}" cy="{tv_ya:.1f}" r="4" fill="#34d399"/><text x="{x_a-16:.1f}" y="{tv_ya+14:.1f}" fill="#34d399">a</text>'
        f'<circle cx="{x_m:.1f}" cy="{tv_ym:.1f}" r="3.5" fill="#f59e0b"/><text x="{x_m+6:.1f}" y="{tv_ym+12:.1f}" fill="#f59e0b">m ({d_m:.0f}mm)</text>'
        f'<circle cx="{x_b:.1f}" cy="{tv_yb:.1f}" r="4" fill="#34d399"/><text x="{x_b+6:.1f}" y="{tv_yb+14:.1f}" fill="#34d399">b</text>'
        # Legend
        f'<text x="20" y="410" fill="#94a3b8">FV a\'b\' (cyan) • TV ab (green) • Δx={dx:.2f}mm • HT={ht_o1:.2f}mm (behind VP if &lt;0) • VT={vt_o1:.2f}mm above HP</text>'
        f'</svg>'
    )
