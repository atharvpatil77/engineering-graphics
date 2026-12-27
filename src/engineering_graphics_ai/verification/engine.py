"""Deterministic BIS SP 46-referenced engineering drawing verification engine.

Distinguishes educational rule checks from formal standards certification and
returns UNKNOWN / NOT_EVALUABLE when evidence is insufficient.
"""

from __future__ import annotations

from engineering_graphics_ai.representation.models import (
    EpistemicStatus,
    FindingMethod,
    FindingVerdict,
    TwoDRepresentation,
    VerificationFinding,
    VisualObservation,
)


def verify_drawing(
    cad_2d: TwoDRepresentation | None = None,
    visual: VisualObservation | None = None,
) -> list[VerificationFinding]:
    """Run deterministic BIS SP 46-referenced checks on available 2D/visual evidence."""
    findings: list[VerificationFinding] = []

    if cad_2d is not None:
        # Rule 1: Units specified
        if cad_2d.units in ("UNKNOWN", "UNITLESS"):
            findings.append(
                VerificationFinding(
                    rule_id="SP46-UNIT-001",
                    title="Drawing units specification",
                    observed_evidence=f"DXF $INSUNITS resolved to '{cad_2d.units}'.",
                    expected_condition="Explicit metric units (mm) configured per BIS SP 46.",
                    verdict=FindingVerdict.WARN,
                    explanation="Missing unit declaration risks scale errors during fabrication and CAD exchange.",
                    suggested_correction="Run UNITS in AutoCAD and set Insertion Scale to Millimeters (INSUNITS=4).",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.VERIFIED,
                )
            )
        else:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-UNIT-001",
                    title="Drawing units specification",
                    observed_evidence=f"DXF $INSUNITS resolved to '{cad_2d.units}'.",
                    expected_condition="Explicit drawing units configured.",
                    verdict=FindingVerdict.PASS,
                    explanation="Drawing declares explicit units in the DXF header.",
                    suggested_correction="No action required.",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.VERIFIED,
                )
            )

        # Rule 2: Dimensions present
        if cad_2d.raw_dimensions:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-DIM-001",
                    title="Dimension annotation presence",
                    observed_evidence=f"{len(cad_2d.raw_dimensions)} DIMENSION entities extracted.",
                    expected_condition="Sufficient non-redundant dimensions to define part geometry.",
                    verdict=FindingVerdict.PASS,
                    explanation="DXF contains explicit DIMENSION entities. Completeness check requires design intent review.",
                    suggested_correction="Verify no over-dimensioning or missing functional tolerances.",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.VERIFIED,
                )
            )
        else:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-DIM-001",
                    title="Dimension annotation presence",
                    observed_evidence="0 DIMENSION entities found in DXF modelspace.",
                    expected_condition="Orthographic/production drawings should include readable dimensions.",
                    verdict=FindingVerdict.WARN,
                    explanation="No CAD DIMENSION entities were detected. Dimensions may be exploded as text/lines or absent.",
                    suggested_correction="Add associative dimensions on a dedicated DIM layer using DIMLINEAR/DIMDIAMETER.",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.VERIFIED,
                )
            )

        # Rule 3: Centerlines for circular features
        if cad_2d.circles:
            if cad_2d.centerline_count > 0:
                findings.append(
                    VerificationFinding(
                        rule_id="SP46-CL-001",
                        title="Centerlines for circular features",
                        observed_evidence=(
                            f"{len(cad_2d.circles)} circles present; "
                            f"{cad_2d.centerline_count} centerline-style segments detected."
                        ),
                        expected_condition="Circular features should have orthogonal centerlines (chain-thin line type).",
                        verdict=FindingVerdict.PASS,
                        explanation="Centerline layer/linetype evidence is present alongside circular geometry.",
                        suggested_correction="Confirm every hole/cylinder has crossing center marks extending slightly past the edge.",
                        method=FindingMethod.DETERMINISTIC,
                        status=EpistemicStatus.VERIFIED,
                    )
                )
            else:
                findings.append(
                    VerificationFinding(
                        rule_id="SP46-CL-001",
                        title="Centerlines for circular features",
                        observed_evidence=(
                            f"{len(cad_2d.circles)} circles present; 0 centerline-style segments detected."
                        ),
                        expected_condition="Circular features require chain-thin centerlines per BIS SP 46.",
                        verdict=FindingVerdict.WARN,
                        explanation="No layer or linetype matching CENTER/CENTRE was found despite circular geometry.",
                        suggested_correction="Create a CENTER layer with CENTER linetype and add center marks (CENTERMARK).",
                        method=FindingMethod.DETERMINISTIC,
                        status=EpistemicStatus.VERIFIED,
                    )
                )
        else:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-CL-001",
                    title="Centerlines for circular features",
                    observed_evidence="No CIRCLE entities observed.",
                    expected_condition="Centerlines checked when circular features exist.",
                    verdict=FindingVerdict.NOT_EVALUABLE,
                    explanation="Not applicable because no DXF circles were extracted.",
                    suggested_correction="N/A.",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.UNKNOWN,
                )
            )

        # Rule 4: Layer discipline
        if len(cad_2d.layers) <= 1:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-LAY-001",
                    title="CAD layer organization",
                    observed_evidence=f"Only {len(cad_2d.layers)} layer(s) detected: {cad_2d.layers}.",
                    expected_condition="Separate layers for visible outlines, hidden lines, centerlines, dimensions, and hatching.",
                    verdict=FindingVerdict.WARN,
                    explanation="Placing all geometry on layer '0' hinders line-weight control and plotting clarity.",
                    suggested_correction="Organize geometry into standard layers (OUTLINE, HIDDEN, CENTER, DIM, HATCH, TEXT).",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.VERIFIED,
                )
            )
        else:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-LAY-001",
                    title="CAD layer organization",
                    observed_evidence=f"{len(cad_2d.layers)} layers detected.",
                    expected_condition="Multiple layers separating geometry and annotation.",
                    verdict=FindingVerdict.PASS,
                    explanation="Drawing uses multiple layers.",
                    suggested_correction="Ensure plotting lineweights follow BIS SP 46 ratios (thick ~2x thin).",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.VERIFIED,
                )
            )

        # Rule 5: Title block
        if cad_2d.title_block_detected:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-TB-001",
                    title="Title block presence",
                    observed_evidence="Title-block keywords detected in DXF text/blocks.",
                    expected_condition="Title block with title, scale, projection symbol, date, and author.",
                    verdict=FindingVerdict.PASS,
                    explanation="Probable title block metadata found.",
                    suggested_correction="Confirm projection angle symbol (1st vs 3rd angle) is shown explicitly.",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.INFERRED,
                )
            )
        else:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-TB-001",
                    title="Title block presence",
                    observed_evidence="No title-block keyword cluster found in modelspace text.",
                    expected_condition="Title block present in bottom-right corner of drawing sheet.",
                    verdict=FindingVerdict.UNKNOWN,
                    explanation="Title block may reside in paperspace layout or as an unexploded/image block.",
                    suggested_correction="Add a standard title block in the layout with scale and projection symbol.",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.UNKNOWN,
                )
            )

        # Rule 6: View alignment heuristic when >= 2 probable views exist
        if len(cad_2d.probable_views) >= 2:
            v0, v1 = cad_2d.probable_views[0].bbox, cad_2d.probable_views[1].bbox
            x_overlap = min(v0.max_x, v1.max_x) - max(v0.min_x, v1.min_x)
            y_overlap = min(v0.max_y, v1.max_y) - max(v0.min_y, v1.min_y)
            if x_overlap > 0 or y_overlap > 0:
                findings.append(
                    VerificationFinding(
                        rule_id="SP46-VIEW-001",
                        title="Orthographic view projection alignment",
                        observed_evidence=f"Detected {len(cad_2d.probable_views)} probable views with horizontal/vertical projection overlap.",
                        expected_condition="Top/front views align vertically; front/side views align horizontally.",
                        verdict=FindingVerdict.PASS,
                        explanation="Adjacent view clusters share aligned projection bounds.",
                        suggested_correction="Check projector continuity for internal hidden lines and hole centers.",
                        method=FindingMethod.DETERMINISTIC,
                        status=EpistemicStatus.INFERRED,
                    )
                )
            else:
                findings.append(
                    VerificationFinding(
                        rule_id="SP46-VIEW-001",
                        title="Orthographic view projection alignment",
                        observed_evidence=f"Detected {len(cad_2d.probable_views)} probable view clusters with no shared X or Y projection band.",
                        expected_condition="Orthographic views should align along shared projection lines.",
                        verdict=FindingVerdict.WARN,
                        explanation="View clusters appear misaligned or represent separated non-orthographic details.",
                        suggested_correction="Align front/top views horizontally and front/side views vertically using construction lines.",
                        method=FindingMethod.DETERMINISTIC,
                        status=EpistemicStatus.INFERRED,
                    )
                )
        else:
            findings.append(
                VerificationFinding(
                    rule_id="SP46-VIEW-001",
                    title="Orthographic view projection alignment",
                    observed_evidence=f"Only {len(cad_2d.probable_views)} probable view cluster(s) detected.",
                    expected_condition="At least 2 separated orthographic views required to verify inter-view alignment.",
                    verdict=FindingVerdict.NOT_EVALUABLE,
                    explanation="Insufficient view separation to run inter-view alignment check.",
                    suggested_correction="N/A for single-view profiles.",
                    method=FindingMethod.DETERMINISTIC,
                    status=EpistemicStatus.UNKNOWN,
                )
            )

    if visual is not None:
        if visual.uncertainties:
            findings.append(
                VerificationFinding(
                    rule_id="VIS-UNC-001",
                    title="Visual readability and completeness",
                    observed_evidence="; ".join(visual.uncertainties[:3]),
                    expected_condition="All annotations, dimensions, and line types clearly legible.",
                    verdict=FindingVerdict.UNKNOWN,
                    explanation="Model-assisted inspection noted visual uncertainty or illegible features.",
                    suggested_correction="Upload a higher-resolution PNG/PDF or the original DXF file.",
                    method=FindingMethod.MODEL_ASSISTED,
                    status=EpistemicStatus.OBSERVED,
                )
            )

    return findings
