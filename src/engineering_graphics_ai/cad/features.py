"""Deterministic manufacturing feature recognition engine.

Uses connected face topology, surface types, orientation/normals, and geometric
bounds rather than primitive counts alone. Never assumes every cylinder is a hole.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from engineering_graphics_ai.representation.models import EpistemicStatus


class RecognizedFeature(BaseModel):
    """Single recognized or candidate manufacturing feature with provenance."""

    feature_id: str
    classification: str
    face_ids: list[str] = Field(default_factory=list)
    location: list[float] | None = None
    dimensions: dict[str, float] = Field(default_factory=dict)
    geometric_evidence: str
    verification_status: EpistemicStatus = EpistemicStatus.INFERRED
    alternative_interpretations: list[str] = Field(default_factory=list)
    manufacturing_notes: str = ""


def recognize_features_from_brep_data(
    faces: list[dict[str, Any]],
    bbox: dict[str, float] | None = None,
) -> list[RecognizedFeature]:
    """Classify engineering features from structured B-Rep face records.

    Expected face dict keys: id, surface_type, area, normal/axis, origin/center,
    radius (optional), orientation ('FORWARD'/'REVERSED'), inner_loop_count,
    adjacent_surface_types (optional).
    """
    features: list[RecognizedFeature] = []
    idx = 1

    # 1. Group cylindrical faces by coaxial axis + origin line for holes/bosses/counterbores
    cyl_faces = [f for f in faces if f.get("surface_type") == "CYLINDER" and f.get("radius")]
    coaxial_groups: list[list[dict[str, Any]]] = []
    for cf in cyl_faces:
        placed = False
        ax = cf.get("axis")
        org = cf.get("origin")
        if ax and org:
            for grp in coaxial_groups:
                g0 = grp[0]
                gax = g0.get("axis")
                gorg = g0.get("origin")
                if gax and gorg:
                    dot = abs(ax[0] * gax[0] + ax[1] * gax[1] + ax[2] * gax[2])
                    if dot > 0.99:
                        dx, dy, dz = org[0] - gorg[0], org[1] - gorg[1], org[2] - gorg[2]
                        cross_sq = (
                            (dy * gax[2] - dz * gax[1]) ** 2
                            + (dz * gax[0] - dx * gax[2]) ** 2
                            + (dx * gax[1] - dy * gax[0]) ** 2
                        )
                        if math.sqrt(cross_sq) < 0.05:
                            grp.append(cf)
                            placed = True
                            break
        if not placed:
            coaxial_groups.append([cf])

    hole_positions_by_r: dict[float, list[RecognizedFeature]] = defaultdict(list)

    for grp in coaxial_groups:
        radii = sorted(set(round(float(f["radius"]), 4) for f in grp))
        orientations = {str(f.get("orientation", "")).upper() for f in grp}
        adj_types = {t for f in grp for t in f.get("adjacent_surface_types", [])}
        is_concave_hint = any(bool(f.get("is_concave")) for f in grp)
        total_area = sum(float(f.get("area", 0.0)) for f in grp)
        face_ids = [str(f.get("id", "")) for f in grp]
        loc = grp[0].get("origin")

        if len(radii) >= 2 and is_concave_hint:
            cls = "COUNTERBORE_OR_STEPPED_HOLE"
            alts = ["Stepped cylindrical bore", "Coaxial boss with fillet collar"]
            status = EpistemicStatus.INFERRED
            note = "Candidate counterbore/stepped bore; inspect axial depth and mating fastener clearance."
        elif "CONE" in adj_types and is_concave_hint:
            cls = "COUNTERSINK_HOLE_CANDIDATE"
            alts = ["Chamfered hole entry", "Conical seat"]
            status = EpistemicStatus.INFERRED
            note = "Cylindrical face adjacent to conical surface; verify included angle (e.g., 82/90 deg)."
        elif is_concave_hint:
            cls = "THROUGH_OR_BLIND_HOLE_CANDIDATE"
            alts = ["Through hole", "Blind hole (if bottom planar/conical cap exists)"]
            status = EpistemicStatus.INFERRED
            note = "Concave cylindrical orientation indicates internal bore; verify bottom face for blind vs through."
        elif any(f.get("is_concave") is False for f in grp):
            cls = "CYLINDRICAL_BOSS_OR_SHAFT"
            alts = ["External boss", "Stepped shaft segment", "Pin/stub"]
            status = EpistemicStatus.INFERRED
            note = "Convex cylindrical orientation indicates external turned/milled surface."
        else:
            cls = "UNDETERMINED_CYLINDRICAL_SURFACE"
            alts = ["Hole", "Boss", "Fillet blend"]
            status = EpistemicStatus.UNKNOWN
            note = "Surface concavity/orientation unavailable; do not assume hole vs boss."

        dims: dict[str, float] = {"radius_mm": radii[0], "diameter_mm": round(radii[0] * 2.0, 4)}
        if len(radii) >= 2:
            dims["secondary_diameter_mm"] = round(radii[-1] * 2.0, 4)
        if total_area > 0:
            dims["surface_area_mm2"] = round(total_area, 4)

        feat = RecognizedFeature(
            feature_id=f"FEAT-{idx:03d}",
            classification=cls,
            face_ids=face_ids,
            location=[round(float(x), 4) for x in loc] if loc else None,
            dimensions=dims,
            geometric_evidence=f"{len(grp)} coaxial cylindrical face(s), orientations={sorted(orientations)}, concave_hint={is_concave_hint}.",
            verification_status=status,
            alternative_interpretations=alts,
            manufacturing_notes=note,
        )
        features.append(feat)
        if "HOLE" in cls:
            hole_positions_by_r[round(radii[0], 2)].append(feat)
        idx += 1

    # 2. Repeated hole patterns
    for r_key, hfeats in hole_positions_by_r.items():
        if len(hfeats) >= 2:
            features.append(
                RecognizedFeature(
                    feature_id=f"FEAT-{idx:03d}",
                    classification="REPEATED_HOLE_PATTERN",
                    face_ids=[fid for hf in hfeats for fid in hf.face_ids],
                    dimensions={"count": float(len(hfeats)), "hole_diameter_mm": round(r_key * 2.0, 4)},
                    geometric_evidence=f"{len(hfeats)} distinct coaxial hole candidates sharing ~{r_key*2:.2f} mm diameter.",
                    verification_status=EpistemicStatus.INFERRED,
                    alternative_interpretations=["Linear bolt pattern", "Circular bolt-hole circle (PCD)"],
                    manufacturing_notes="Interpretation only; confirm spacing/PCD tolerances from drawing.",
                )
            )
            idx += 1

    # 3. Planar mounting surfaces (largest planes with inner loops)
    planar_faces = [f for f in faces if f.get("surface_type") == "PLANE"]
    for pf in sorted(planar_faces, key=lambda x: float(x.get("area", 0.0)), reverse=True)[:5]:
        inner_loops = int(pf.get("inner_loop_count", 0))
        area = float(pf.get("area", 0.0))
        if inner_loops >= 1 or area > 0:
            cls = "PLANAR_MOUNTING_FACE_WITH_OPENINGS" if inner_loops >= 1 else "PLANAR_FACE"
            features.append(
                RecognizedFeature(
                    feature_id=f"FEAT-{idx:03d}",
                    classification=cls,
                    face_ids=[str(pf.get("id", ""))],
                    location=[round(float(x), 4) for x in pf["origin"]] if pf.get("origin") else None,
                    dimensions={"area_mm2": round(area, 4), "inner_loops": float(inner_loops)},
                    geometric_evidence=f"Planar face with {inner_loops} inner loop(s) and area={area:.3f}.",
                    verification_status=EpistemicStatus.OBSERVED,
                    alternative_interpretations=["Datum surface", "Parting face", "Pocket floor"],
                    manufacturing_notes="Large planar face with inner loops is a candidate datum or mounting face.",
                )
            )
            idx += 1

    # 4. Conical faces (chamfers / countersinks)
    for cf in [f for f in faces if f.get("surface_type") == "CONE"][:8]:
        features.append(
            RecognizedFeature(
                feature_id=f"FEAT-{idx:03d}",
                classification="CHAMFER_OR_COUNTERSINK_CANDIDATE",
                face_ids=[str(cf.get("id", ""))],
                location=[round(float(x), 4) for x in cf["origin"]] if cf.get("origin") else None,
                dimensions={"area_mm2": round(float(cf.get("area", 0.0)), 4)},
                geometric_evidence="Conical B-Rep face detected.",
                verification_status=EpistemicStatus.INFERRED,
                alternative_interpretations=["Edge chamfer", "Countersink", "Tapered bore/shaft"],
                manufacturing_notes="Confirm taper angle and adjacent face context.",
            )
        )
        idx += 1

    # 5. Toroidal faces (fillets / rounds / O-ring grooves)
    for tf in [f for f in faces if f.get("surface_type") == "TORUS"][:8]:
        features.append(
            RecognizedFeature(
                feature_id=f"FEAT-{idx:03d}",
                classification="FILLET_OR_GROOVE_CANDIDATE",
                face_ids=[str(tf.get("id", ""))],
                location=[round(float(x), 4) for x in tf["origin"]] if tf.get("origin") else None,
                dimensions={"area_mm2": round(float(tf.get("area", 0.0)), 4)},
                geometric_evidence="Toroidal B-Rep face detected.",
                verification_status=EpistemicStatus.INFERRED,
                alternative_interpretations=["Corner fillet/round", "O-ring/relief groove"],
                manufacturing_notes="Toroidal blends typically indicate fillets or annular grooves.",
            )
        )
        idx += 1

    return features
