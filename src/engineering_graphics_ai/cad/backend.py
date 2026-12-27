"""Pluggable CAD geometry backend interface with OpenCASCADE (OCP) and fallback modes.

Never silently presents approximate parser results as exact B-Rep measurements.
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from engineering_graphics_ai.cad.cache import GLOBAL_CAD_CACHE
from engineering_graphics_ai.cad.features import recognize_features_from_brep_data
from engineering_graphics_ai.cad.iges_analyzer import analyze_iges_bytes
from engineering_graphics_ai.cad.step_analyzer import analyze_step_bytes
from engineering_graphics_ai.representation.models import (
    BoundingBox3D,
    CircularEdge3D,
    CylinderFeature3D,
    EpistemicStatus,
    PlanarFace3D,
    ThreeDRepresentation,
)


def is_ocp_available() -> bool:
    """Return True if OpenCASCADE (cadquery-ocp / OCP) is importable."""
    try:
        from OCP.Bnd import Bnd_Box  # noqa: F401
        from OCP.STEPControl import STEPControl_Reader  # noqa: F401

        return True
    except ImportError:
        return False


def analyze_cad_with_backend(
    data: bytes,
    filename: str,
    fmt: str = "STEP",
    use_cache: bool = True,
) -> dict[str, Any]:
    """Analyze STEP or IGES bytes via OpenCASCADE B-Rep kernel when available, else fallback."""
    fmt_u = fmt.upper().replace("STP", "STEP").replace("IGS", "IGES")

    def _compute() -> dict[str, Any]:
        if is_ocp_available():
            try:
                return _analyze_with_ocp(data, filename, fmt_u)
            except Exception as exc:
                fallback = _analyze_fallback(data, filename, fmt_u)
                fallback["warnings"].append(f"OpenCASCADE import failed ({exc}); fell back to lightweight indexer.")
                return fallback
        return _analyze_fallback(data, filename, fmt_u)

    if use_cache:
        result, hit = GLOBAL_CAD_CACHE.get_or_compute(f"brep:{fmt_u}", data, _compute)
        out = dict(result)
        out["cache_hit"] = hit
        return out
    res = _compute()
    res["cache_hit"] = False
    return res


def _analyze_fallback(data: bytes, filename: str, fmt: str) -> dict[str, Any]:
    rep = analyze_step_bytes(data, filename) if fmt == "STEP" else analyze_iges_bytes(data, filename)
    return {
        "backend": rep.backend,
        "execution_mode": "lightweight_parser_fallback",
        "is_exact_kernel": False,
        "representation": rep.model_dump(),
        "validity": {"is_valid_brep": None, "note": "Not evaluated without OpenCASCADE kernel."},
        "mass_properties": {"volume": None, "surface_area": None, "centroid": None, "physical_mass": None},
        "features": [],
        "assembly": {"is_assembly": False, "component_count": 1, "note": "Assembly tree requires OpenCASCADE XCAF/B-Rep."},
        "warnings": list(rep.warnings),
        "limitations": list(rep.limitations),
    }


def _load_ocp_shape(data: bytes, fmt: str, suffix: str) -> Any:
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.IGESControl import IGESControl_Reader
    from OCP.STEPControl import STEPControl_Reader

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        reader = STEPControl_Reader() if fmt == "STEP" else IGESControl_Reader()
        status = reader.ReadFile(tmp_path)
        if status != IFSelect_RetDone:
            raise RuntimeError(f"{fmt} reader returned status {status}")
        reader.TransferRoots()
        shape = reader.OneShape()
        if shape.IsNull():
            raise RuntimeError(f"{fmt} imported null shape")
        return shape
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _analyze_with_ocp(data: bytes, filename: str, fmt: str) -> dict[str, Any]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import (
        GeomAbs_BSplineCurve,
        GeomAbs_BSplineSurface,
        GeomAbs_Circle,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Ellipse,
        GeomAbs_Line,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_SurfaceOfExtrusion,
        GeomAbs_SurfaceOfRevolution,
        GeomAbs_Torus,
    )
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS

    suffix = ".stp" if fmt == "STEP" else ".igs"
    shape = _load_ocp_shape(data, fmt, suffix)

    # Validity check
    try:
        checker = BRepCheck_Analyzer(shape)
        is_valid = bool(checker.IsValid())
    except Exception:
        is_valid = None

    # Exact bounding box (version-safe across OCP 7.x / 8.x)
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box)
    pmin = box.CornerMin()
    pmax = box.CornerMax()
    xmin, ymin, zmin = float(pmin.X()), float(pmin.Y()), float(pmin.Z())
    xmax, ymax, zmax = float(pmax.X()), float(pmax.Y()), float(pmax.Z())
    bbox = BoundingBox3D(
        min_x=round(float(xmin), 6),
        min_y=round(float(ymin), 6),
        min_z=round(float(zmin), 6),
        max_x=round(float(xmax), 6),
        max_y=round(float(ymax), 6),
        max_z=round(float(zmax), 6),
        method="EXACT_OPENCASCADE_BND_BOX",
        is_exact_brep=True,
    )

    # Exact topology counts (version-safe across OCP 7.x / 8.x)
    def _unique_shapes(topo_type: Any) -> list[Any]:
        seen: list[Any] = []
        exp = TopExp_Explorer(shape, topo_type)
        while exp.More():
            cur = exp.Current()
            if not any(cur.IsSame(prev) for prev in seen):
                seen.append(cur)
            exp.Next()
        return seen

    n_solids = len(_unique_shapes(TopAbs_SOLID))
    n_shells = len(_unique_shapes(TopAbs_SHELL))
    n_faces = len(_unique_shapes(TopAbs_FACE))
    unique_edges = _unique_shapes(TopAbs_EDGE)
    n_edges = len(unique_edges)
    n_verts = len(_unique_shapes(TopAbs_VERTEX))

    # Mass properties (exact B-Rep surface area; volume ONLY for valid closed solids)
    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, sprops)
    surface_area = round(float(sprops.Mass()), 6)
    s_cog = sprops.CentreOfMass()
    centroid = [round(float(s_cog.X()), 6), round(float(s_cog.Y()), 6), round(float(s_cog.Z()), 6)]

    volume: float | None = None
    if n_solids > 0:
        vprops = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vprops)
        vol_val = float(vprops.Mass())
        if vol_val > 0:
            volume = round(vol_val, 6)
            v_cog = vprops.CentreOfMass()
            centroid = [round(float(v_cog.X()), 6), round(float(v_cog.Y()), 6), round(float(v_cog.Z()), 6)]

    # Surface & face extraction
    surf_name_map = {
        GeomAbs_Plane: "PLANE",
        GeomAbs_Cylinder: "CYLINDER",
        GeomAbs_Cone: "CONE",
        GeomAbs_Sphere: "SPHERE",
        GeomAbs_Torus: "TORUS",
        GeomAbs_BSplineSurface: "BSPLINE_SURFACE",
        GeomAbs_SurfaceOfRevolution: "SURFACE_OF_REVOLUTION",
        GeomAbs_SurfaceOfExtrusion: "SURFACE_OF_EXTRUSION",
    }
    curve_name_map = {
        GeomAbs_Line: "LINE",
        GeomAbs_Circle: "CIRCLE",
        GeomAbs_Ellipse: "ELLIPSE",
        GeomAbs_BSplineCurve: "BSPLINE_CURVE",
    }

    surface_counts: Counter[str] = Counter()
    curve_counts: Counter[str] = Counter()
    cylinders: list[CylinderFeature3D] = []
    circular_edges: list[CircularEdge3D] = []
    planar_faces: list[PlanarFace3D] = []
    face_records: list[dict[str, Any]] = []

    face_exp = TopExp_Explorer(shape, TopAbs_FACE)
    f_idx = 0
    while face_exp.More():
        f_idx += 1
        face = TopoDS.Face(face_exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        stype_enum = surf.GetType()
        stype = surf_name_map.get(stype_enum, "OTHER_SURFACE")
        surface_counts[stype] += 1

        orient_rev = face.Orientation() == TopAbs_REVERSED
        orient_str = "REVERSED" if orient_rev else "FORWARD"

        # Count wires -> inner loops = max(0, wire_count - 1)
        w_seen: list[Any] = []
        w_exp = TopExp_Explorer(face, TopAbs_WIRE)
        while w_exp.More():
            wc = w_exp.Current()
            if not any(wc.IsSame(prev) for prev in w_seen):
                w_seen.append(wc)
            w_exp.Next()
        inner_loops = max(0, len(w_seen) - 1)

        fprops = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, fprops)
        farea = float(fprops.Mass())

        frec: dict[str, Any] = {
            "id": f"F{f_idx}",
            "surface_type": stype,
            "area": farea,
            "orientation": orient_str,
            "inner_loop_count": inner_loops,
        }

        if stype_enum == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            r = float(cyl.Radius())
            loc = cyl.Axis().Location()
            ax = cyl.Axis().Direction()
            origin = (round(float(loc.X()), 6), round(float(loc.Y()), 6), round(float(loc.Z()), 6))
            axis = (round(float(ax.X()), 6), round(float(ax.Y()), 6), round(float(ax.Z()), 6))
            # OpenCASCADE convention: REVERSED cylinder face orientation on a solid indicates internal concave bore
            is_concave = bool(orient_rev) if n_solids > 0 else None
            cylinders.append(
                CylinderFeature3D(
                    radius=round(r, 6),
                    origin=origin,
                    axis=axis,
                    entity_id=f"F{f_idx}",
                    status=EpistemicStatus.VERIFIED,
                    inferred_role="INTERNAL_BORE_CANDIDATE" if is_concave else ("EXTERNAL_CYLINDER_CANDIDATE" if is_concave is False else "UNDETERMINED"),
                )
            )
            frec.update({"radius": r, "origin": origin, "axis": axis, "is_concave": is_concave})

        elif stype_enum == GeomAbs_Plane:
            pln = surf.Plane()
            loc = pln.Axis().Location()
            ax = pln.Axis().Direction()
            sign = -1.0 if orient_rev else 1.0
            origin = (round(float(loc.X()), 6), round(float(loc.Y()), 6), round(float(loc.Z()), 6))
            normal = (round(float(ax.X()) * sign, 6), round(float(ax.Y()) * sign, 6), round(float(ax.Z()) * sign, 6))
            planar_faces.append(PlanarFace3D(origin=origin, normal=normal, entity_id=f"F{f_idx}", status=EpistemicStatus.VERIFIED))
            frec.update({"origin": origin, "normal": normal})

        elif stype_enum in (GeomAbs_Cone, GeomAbs_Torus, GeomAbs_Sphere):
            try:
                cog = fprops.CentreOfMass()
                frec["origin"] = (round(float(cog.X()), 6), round(float(cog.Y()), 6), round(float(cog.Z()), 6))
            except Exception:
                pass

        face_records.append(frec)
        face_exp.Next()

    # Edge curve inspection
    for i, e_shape in enumerate(unique_edges, start=1):
        edge = TopoDS.Edge(e_shape)
        try:
            if BRep_Tool.Degenerated_s(edge):
                continue
            curve = BRepAdaptor_Curve(edge)
            ctype = curve_name_map.get(curve.GetType(), "OTHER_CURVE")
            curve_counts[ctype] += 1
            if curve.GetType() == GeomAbs_Circle:
                circ = curve.Circle()
                loc = circ.Axis().Location()
                ax = circ.Axis().Direction()
                circular_edges.append(
                    CircularEdge3D(
                        radius=round(float(circ.Radius()), 6),
                        origin=(round(float(loc.X()), 6), round(float(loc.Y()), 6), round(float(loc.Z()), 6)),
                        axis=(round(float(ax.X()), 6), round(float(ax.Y()), 6), round(float(ax.Z()), 6)),
                        entity_id=f"E{i}",
                        status=EpistemicStatus.VERIFIED,
                    )
                )
        except Exception:
            continue

    features = recognize_features_from_brep_data(face_records, bbox=bbox.model_dump())

    # Assembly summary based on solid count (explicit limitation when monolithic)
    assembly_info: dict[str, Any] = {
        "is_assembly": n_solids > 1,
        "component_count": max(1, n_solids),
        "components": [],
        "note": (
            f"Detected {n_solids} distinct B-Rep solid bodies."
            if n_solids > 1
            else "Single monolithic solid/surface body; hierarchical assembly structure unavailable."
        ),
    }

    rep = ThreeDRepresentation(
        filename=filename,
        format=fmt,
        backend="opencascade_ocp",
        is_exact_kernel=True,
        units="MILLIMETERS" if fmt == "STEP" else "DECLARED_BY_IGES",
        unit_scale_to_mm=1.0 if fmt == "STEP" else None,
        metadata={"is_valid_brep": is_valid, "solid_count": n_solids},
        topology_counts={
            "solids": n_solids,
            "shells": n_shells,
            "faces": n_faces,
            "edges": n_edges,
            "vertices": n_verts,
        },
        surface_counts=dict(surface_counts),
        curve_counts=dict(curve_counts),
        cylinders=cylinders,
        circular_edges=circular_edges,
        planar_faces=planar_faces,
        bbox=bbox,
        volume=volume,
        surface_area=surface_area,
        is_watertight=(n_solids > 0 and is_valid is True),
        inferred_features=[f.model_dump() for f in features],
        parser_status="EXACT_BREP_PARSED",
        limitations=[
            "Physical mass is NOT computed without a verified material density.",
            "Original CAD feature design history (sketch constraints/extrude order) is not preserved in STEP/IGES.",
            *([] if n_solids > 0 else ["Imported shape contains no closed solid bodies; solid volume intentionally omitted."]),
        ],
    )

    return {
        "backend": "opencascade_ocp",
        "execution_mode": "geometry_kernel_exact",
        "is_exact_kernel": True,
        "representation": rep.model_dump(),
        "validity": {"is_valid_brep": is_valid, "has_closed_solids": n_solids > 0},
        "mass_properties": {
            "volume": volume,
            "surface_area": surface_area,
            "centroid": centroid,
            "physical_mass": None,
            "mass_note": "Material density not supplied.",
        },
        "features": [f.model_dump() for f in features],
        "assembly": assembly_info,
        "warnings": [],
        "limitations": list(rep.limitations),
    }


def tessellate_for_preview(data: bytes, fmt: str = "STEP", linear_deflection: float = 0.5) -> dict[str, Any]:
    """Generate a lightweight triangle mesh (vertices + faces) for browser Three.js preview."""
    if not is_ocp_available():
        return {"supported": False, "reason": "OpenCASCADE (OCP) backend is not installed."}

    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    fmt_u = fmt.upper().replace("STP", "STEP").replace("IGS", "IGES")
    suffix = ".stp" if fmt_u == "STEP" else ".igs"
    shape = _load_ocp_shape(data, fmt_u, suffix)

    BRepMesh_IncrementalMesh(shape, linear_deflection, False, 0.5, True)

    vertices: list[float] = []
    faces: list[int] = []
    offset = 0

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n_nodes = tri.NbNodes()
            n_tris = tri.NbTriangles()
            for i in range(1, n_nodes + 1):
                p = tri.Node(i).Transformed(trsf)
                vertices.extend([round(p.X(), 4), round(p.Y(), 4), round(p.Z(), 4)])
            for i in range(1, n_tris + 1):
                t = tri.Triangle(i)
                a, b, c = t.Get()
                faces.extend([offset + a - 1, offset + b - 1, offset + c - 1])
            offset += n_nodes
        exp.Next()

    if not vertices:
        return {"supported": False, "reason": "No triangulation facets produced."}

    return {
        "supported": True,
        "backend": "opencascade_ocp",
        "is_visualization_tessellation": True,
        "vertex_count": len(vertices) // 3,
        "triangle_count": len(faces) // 3,
        "vertices": vertices,
        "faces": faces,
    }
