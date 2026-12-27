"""Unified cross-modal engineering reasoning orchestrator."""

from __future__ import annotations

from engineering_graphics_ai.cad import (
    analyze_dxf_bytes,
    analyze_iges_bytes,
    analyze_step_bytes,
    analyze_stl_bytes,
)
from engineering_graphics_ai.intelligence import CorrespondenceConfig, compare_2d_and_3d
from engineering_graphics_ai.representation.models import (
    EpistemicStatus,
    EvidenceItem,
    ThreeDRepresentation,
    TwoDRepresentation,
    UnifiedEngineeringRepresentation,
    VisualObservation,
)
from engineering_graphics_ai.verification import verify_drawing
from engineering_graphics_ai.visual import inspect_visual_bytes


def build_unified_representation(
    *,
    query: str | None = None,
    visual_file: tuple[str, bytes] | None = None,
    dxf_file: tuple[str, bytes] | None = None,
    cad_3d_file: tuple[str, bytes] | None = None,
    correspondence_config: CorrespondenceConfig | None = None,
) -> tuple[UnifiedEngineeringRepresentation, list[tuple[bytes, str]]]:
    """Build a UnifiedEngineeringRepresentation from any combination of modalities."""
    visual_obs: VisualObservation | None = None
    images_for_llm: list[tuple[bytes, str]] = []
    cad_2d: TwoDRepresentation | None = None
    cad_3d: ThreeDRepresentation | None = None
    evidence: list[EvidenceItem] = []
    limitations: list[str] = []

    if visual_file is not None:
        v_name, v_bytes = visual_file
        visual_obs, images_for_llm = inspect_visual_bytes(v_name, v_bytes)
        evidence.append(
            EvidenceItem(
                source=v_name,
                status=EpistemicStatus.OBSERVED,
                summary=f"Visual input validated ({visual_obs.media_type}, {visual_obs.width}x{visual_obs.height}px).",
            )
        )
        limitations.extend(visual_obs.uncertainties)

    if dxf_file is not None:
        d_name, d_bytes = dxf_file
        cad_2d = analyze_dxf_bytes(d_bytes, filename=d_name)
        evidence.append(
            EvidenceItem(
                source=d_name,
                status=EpistemicStatus.OBSERVED,
                summary=(
                    f"DXF parsed: {sum(cad_2d.entity_counts.values())} entities, "
                    f"{len(cad_2d.circles)} circles, {len(cad_2d.lines)} line segments, "
                    f"{len(cad_2d.raw_dimensions)} dimensions, units={cad_2d.units}."
                ),
            )
        )
        limitations.extend(cad_2d.warnings)

    if cad_3d_file is not None:
        m_name, m_bytes = cad_3d_file
        lower = m_name.lower()
        if lower.endswith((".step", ".stp")):
            cad_3d = analyze_step_bytes(m_bytes, filename=m_name)
        elif lower.endswith(".stl"):
            cad_3d = analyze_stl_bytes(m_bytes, filename=m_name)
        elif lower.endswith((".iges", ".igs")):
            cad_3d = analyze_iges_bytes(m_bytes, filename=m_name)
        else:
            raise ValueError(f"Unsupported 3D CAD format for '{m_name}'. Supported: STEP/STP, STL, IGES/IGS.")
        evidence.append(
            EvidenceItem(
                source=m_name,
                status=EpistemicStatus.OBSERVED,
                summary=(
                    f"{cad_3d.format} analyzed via {cad_3d.backend}: "
                    f"status={cad_3d.parser_status}, cylinders={len(cad_3d.cylinders)}, "
                    f"planar_faces={len(cad_3d.planar_faces)}."
                ),
            )
        )
        limitations.extend(cad_3d.limitations)

    findings = verify_drawing(cad_2d=cad_2d, visual=visual_obs)
    if findings:
        evidence.append(
            EvidenceItem(
                source="verification_engine",
                status=EpistemicStatus.VERIFIED,
                summary=f"Executed {len(findings)} BIS SP 46-referenced checks.",
            )
        )

    correspondence = None
    if cad_2d is not None and cad_3d is not None:
        correspondence = compare_2d_and_3d(cad_2d, cad_3d, config=correspondence_config)
        evidence.append(
            EvidenceItem(
                source="correspondence_engine",
                status=EpistemicStatus.VERIFIED,
                summary=(
                    f"Cross-modal correspondence ({correspondence.variant}): "
                    f"{correspondence.overall_verdict.value} (decisive={correspondence.decisive})."
                ),
            )
        )

    return (
        UnifiedEngineeringRepresentation(
            query=query,
            visual=visual_obs,
            cad_2d=cad_2d,
            cad_3d=cad_3d,
            verification_findings=findings,
            correspondence=correspondence,
            evidence_chain=evidence,
            limitations=list(dict.fromkeys(limitations)),
        ),
        images_for_llm,
    )
