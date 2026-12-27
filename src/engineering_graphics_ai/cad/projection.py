"""Automatic orthographic projection and vector SVG generator using OpenCASCADE HLR."""

from __future__ import annotations

import math
from typing import Any

from engineering_graphics_ai.cad.backend import _load_ocp_shape, is_ocp_available

# Canonical viewing directions (from origin looking toward -dir)
VIEW_DIRECTIONS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "side": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "isometric": ((1.0, -1.0, 1.0), (0.0, 0.0, 1.0)),
}


def project_cad_to_2d(
    data: bytes,
    fmt: str = "STEP",
    view_name: str = "front",
    include_hidden: bool = True,
    max_edges: int = 400,
) -> dict[str, Any]:
    """Generate projected 2D edges (visible & hidden) and derived vector SVG for a 3D model."""
    if not is_ocp_available():
        return {
            "supported": False,
            "reason": "OpenCASCADE (OCP) backend is required for exact HLR orthographic projection.",
            "svg": "",
            "visible_segments": [],
            "hidden_segments": [],
        }

    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    vkey = view_name.lower()
    if vkey not in VIEW_DIRECTIONS:
        vkey = "front"
    dir_vec, up_vec = VIEW_DIRECTIONS[vkey]

    fmt_u = fmt.upper().replace("STP", "STEP").replace("IGS", "IGES")
    suffix = ".stp" if fmt_u == "STEP" else ".igs"
    shape = _load_ocp_shape(data, fmt_u, suffix)

    # Construct orthonormal right-handed projection frame
    ax_dir = gp_Dir(*dir_vec)
    up_dir = gp_Dir(*up_vec)
    # Cross product for X axis; fallback if parallel
    if abs(dir_vec[0] * up_vec[0] + dir_vec[1] * up_vec[1] + dir_vec[2] * up_vec[2]) > 0.99:
        up_dir = gp_Dir(0.0, 1.0, 0.0)
    z_vec = dir_vec
    z_mag = math.sqrt(sum(v * v for v in z_vec))
    z_n = tuple(v / z_mag for v in z_vec)
    u_vec = (up_dir.X(), up_dir.Y(), up_dir.Z())
    # x = u x z
    x_v = (u_vec[1] * z_n[2] - u_vec[2] * z_n[1], u_vec[2] * z_n[0] - u_vec[0] * z_n[2], u_vec[0] * z_n[1] - u_vec[1] * z_n[0])
    x_mag = math.sqrt(sum(v * v for v in x_v))
    x_dir = gp_Dir(x_v[0] / x_mag, x_v[1] / x_mag, x_v[2] / x_mag)
    ax2 = gp_Ax2(gp_Pnt(0, 0, 0), ax_dir, x_dir)

    hlr = HLRBRep_Algo()
    hlr.Add(shape)
    hlr.Projector(HLRAlgo_Projector(ax2))
    hlr.Update()
    hlr.Hide()

    hlr_shapes = HLRBRep_HLRToShape(hlr)

    def _extract_polylines(compound: Any) -> list[list[tuple[float, float]]]:
        if compound.IsNull():
            return []
        out: list[list[tuple[float, float]]] = []
        exp = TopExp_Explorer(compound, TopAbs_EDGE)
        count = 0
        while exp.More() and count < max_edges:
            edge = TopoDS.Edge(exp.Current())
            try:
                BRepLib.BuildCurve3d_s(edge)
                curve = BRepAdaptor_Curve(edge)
                u0, u1 = curve.FirstParameter(), curve.LastParameter()
                if math.isfinite(u0) and math.isfinite(u1) and u1 > u0:
                    steps = 1 if curve.GetType() == 0 else 12  # 0 = GeomAbs_Line
                    pts = []
                    for s in range(steps + 1):
                        u = u0 + (u1 - u0) * (s / steps)
                        p = curve.Value(u)
                        pts.append((round(float(p.X()), 4), round(float(p.Y()), 4)))
                    out.append(pts)
                    count += 1
            except Exception:
                pass
            exp.Next()
        return out

    vis_lines = _extract_polylines(hlr_shapes.VCompound()) + _extract_polylines(hlr_shapes.OutLineVCompound())
    hid_lines = (_extract_polylines(hlr_shapes.HCompound()) + _extract_polylines(hlr_shapes.OutLineHCompound())) if include_hidden else []

    # Compute SVG viewBox
    all_pts = [p for poly in (vis_lines + hid_lines) for p in poly]
    if all_pts:
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max(max_x - min_x, 1e-3)
        h = max(max_y - min_y, 1e-3)
        pad = max(w, h) * 0.08
    else:
        min_x, min_y, max_x, max_y, w, h, pad = 0.0, 0.0, 100.0, 100.0, 100.0, 100.0, 5.0

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{min_x - pad:.3f} {-max_y - pad:.3f} {w + 2*pad:.3f} {h + 2*pad:.3f}" style="background:#0b1120;width:100%;height:100%">',
    ]
    stroke_w = max(w, h) * 0.004
    for poly in hid_lines:
        d = "M " + " L ".join(f"{x:.3f},{-y:.3f}" for x, y in poly)
        svg_parts.append(f'<path d="{d}" fill="none" stroke="#64748b" stroke-width="{stroke_w*0.7:.4f}" stroke-dasharray="{stroke_w*3:.4f},{stroke_w*2:.4f}"/>')
    for poly in vis_lines:
        d = "M " + " L ".join(f"{x:.3f},{-y:.3f}" for x, y in poly)
        svg_parts.append(f'<path d="{d}" fill="none" stroke="#38bdf8" stroke-width="{stroke_w:.4f}" stroke-linecap="round"/>')
    svg_parts.append("</svg>")

    # Flatten to line segments for spatial correspondence
    vis_segs = [
        [poly[i][0], poly[i][1], poly[i + 1][0], poly[i + 1][1]]
        for poly in vis_lines
        for i in range(len(poly) - 1)
    ]
    hid_segs = [
        [poly[i][0], poly[i][1], poly[i + 1][0], poly[i + 1][1]]
        for poly in hid_lines
        for i in range(len(poly) - 1)
    ]

    return {
        "supported": True,
        "backend": "opencascade_ocp_hlr",
        "view_name": vkey,
        "direction": list(dir_vec),
        "visible_edge_count": len(vis_lines),
        "hidden_edge_count": len(hid_lines),
        "bbox_2d": {"min_x": min_x, "min_y": min_y, "max_x": max_x, "max_y": max_y} if all_pts else None,
        "visible_segments": vis_segs[:600],
        "hidden_segments": hid_segs[:400],
        "svg": "\n".join(svg_parts),
    }
