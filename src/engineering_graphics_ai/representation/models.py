"""Unified Engineering Representation schemas with explicit epistemic status and provenance."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EpistemicStatus(str, Enum):
    """Explicit epistemic status required on every observation and claim."""

    OBSERVED = "OBSERVED"
    RETRIEVED = "RETRIEVED"
    INFERRED = "INFERRED"
    VERIFIED = "VERIFIED"
    UNKNOWN = "UNKNOWN"


class Verdict(str, Enum):
    """Cross-modal correspondence verdict."""

    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    UNDETERMINED = "UNDETERMINED"


class FindingVerdict(str, Enum):
    """Verification rule finding verdict."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_EVALUABLE = "NOT_EVALUABLE"


class FindingMethod(str, Enum):
    """How a verification finding was produced."""

    DETERMINISTIC = "DETERMINISTIC"
    MODEL_ASSISTED = "MODEL_ASSISTED"


class EvidenceItem(BaseModel):
    """Single auditable piece of evidence with source provenance."""

    source: str
    status: EpistemicStatus
    summary: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    data: dict[str, Any] = Field(default_factory=dict)


class BoundingBox2D(BaseModel):
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def width(self) -> float:
        return max(0.0, self.max_x - self.min_x)

    @property
    def height(self) -> float:
        return max(0.0, self.max_y - self.min_y)


class BoundingBox3D(BaseModel):
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float
    method: str = "APPROXIMATE_CARTESIAN_EXTREMA"
    is_exact_brep: bool = False

    @property
    def dx(self) -> float:
        return max(0.0, self.max_x - self.min_x)

    @property
    def dy(self) -> float:
        return max(0.0, self.max_y - self.min_y)

    @property
    def dz(self) -> float:
        return max(0.0, self.max_z - self.min_z)

    def sorted_extents(self) -> tuple[float, float, float]:
        vals = sorted([self.dx, self.dy, self.dz])
        return (vals[0], vals[1], vals[2])


class LineSegment2D(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    layer: str = "0"
    linetype: str = "BYLAYER"

    @property
    def length(self) -> float:
        return ((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2) ** 0.5


class CircleFeature2D(BaseModel):
    cx: float
    cy: float
    radius: float
    layer: str = "0"
    linetype: str = "BYLAYER"
    status: EpistemicStatus = EpistemicStatus.OBSERVED

    @property
    def diameter(self) -> float:
        return self.radius * 2.0


class ArcFeature2D(BaseModel):
    cx: float
    cy: float
    radius: float
    start_angle_deg: float
    end_angle_deg: float
    layer: str = "0"
    status: EpistemicStatus = EpistemicStatus.OBSERVED

    @property
    def diameter(self) -> float:
        return self.radius * 2.0


class CylinderFeature3D(BaseModel):
    radius: float
    origin: tuple[float, float, float] | None = None
    axis: tuple[float, float, float] | None = None
    height: float | None = None
    entity_id: str | None = None
    status: EpistemicStatus = EpistemicStatus.OBSERVED
    inferred_role: str = "UNDETERMINED_CYLINDRICAL_SURFACE"

    @property
    def diameter(self) -> float:
        return self.radius * 2.0


class CircularEdge3D(BaseModel):
    radius: float
    origin: tuple[float, float, float] | None = None
    axis: tuple[float, float, float] | None = None
    entity_id: str | None = None
    status: EpistemicStatus = EpistemicStatus.OBSERVED


class PlanarFace3D(BaseModel):
    origin: tuple[float, float, float] | None = None
    normal: tuple[float, float, float] | None = None
    entity_id: str | None = None
    status: EpistemicStatus = EpistemicStatus.OBSERVED


class DrawingView2D(BaseModel):
    view_id: str
    bbox: BoundingBox2D
    entity_count: int
    label: str | None = None
    inferred_type: str = "UNKNOWN_VIEW"
    status: EpistemicStatus = EpistemicStatus.INFERRED


class TwoDRepresentation(BaseModel):
    """Normalized 2D CAD representation extracted from DXF (or compatible source)."""

    filename: str
    format: str = "DXF"
    units: str = "UNKNOWN"
    unit_scale_to_mm: float | None = None
    dxf_version: str | None = None
    entity_counts: dict[str, int] = Field(default_factory=dict)
    layers: list[str] = Field(default_factory=list)
    linetypes: list[str] = Field(default_factory=list)
    block_names: list[str] = Field(default_factory=list)
    insert_count: int = 0
    dimensions_mm: list[float] = Field(default_factory=list)
    raw_dimensions: list[dict[str, Any]] = Field(default_factory=list)
    texts: list[str] = Field(default_factory=list)
    lines: list[LineSegment2D] = Field(default_factory=list)
    circles: list[CircleFeature2D] = Field(default_factory=list)
    arcs: list[ArcFeature2D] = Field(default_factory=list)
    closed_profile_count: int = 0
    concentric_groups: list[dict[str, Any]] = Field(default_factory=list)
    probable_views: list[DrawingView2D] = Field(default_factory=list)
    inferred_features: list[dict[str, Any]] = Field(default_factory=list)
    title_block_detected: bool = False
    centerline_count: int = 0
    hidden_line_count: int = 0
    bbox: BoundingBox2D | None = None
    parser_status: str = "PARSED"
    warnings: list[str] = Field(default_factory=list)


class ThreeDRepresentation(BaseModel):
    """Normalized 3D CAD representation extracted from STEP/STL/IGES."""

    filename: str
    format: str
    backend: str = "pure_python_step_indexer"
    is_exact_kernel: bool = False
    units: str = "UNKNOWN"
    unit_scale_to_mm: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    topology_counts: dict[str, int] = Field(default_factory=dict)
    surface_counts: dict[str, int] = Field(default_factory=dict)
    curve_counts: dict[str, int] = Field(default_factory=dict)
    cylinders: list[CylinderFeature3D] = Field(default_factory=list)
    circular_edges: list[CircularEdge3D] = Field(default_factory=list)
    planar_faces: list[PlanarFace3D] = Field(default_factory=list)
    bbox: BoundingBox3D | None = None
    volume: float | None = None
    surface_area: float | None = None
    is_watertight: bool | None = None
    inferred_features: list[dict[str, Any]] = Field(default_factory=list)
    symmetry_hints: list[str] = Field(default_factory=list)
    parser_status: str = "PARTIAL_INDEXED"
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class VisualObservation(BaseModel):
    """Structured observation extracted from an uploaded drawing image or PDF."""

    filename: str
    media_type: str
    width: int | None = None
    height: int | None = None
    page_count: int | None = None
    drawing_type: str = "UNKNOWN"
    detected_views: list[str] = Field(default_factory=list)
    visible_features: list[str] = Field(default_factory=list)
    visible_dimensions: list[str] = Field(default_factory=list)
    annotations: list[str] = Field(default_factory=list)
    line_conventions_seen: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    raw_description: str = ""
    status: EpistemicStatus = EpistemicStatus.OBSERVED
    method: FindingMethod = FindingMethod.MODEL_ASSISTED


class VerificationFinding(BaseModel):
    """Single BIS SP 46-referenced or geometric verification finding."""

    rule_id: str
    title: str
    standard_ref: str = "Educational BIS SP 46 convention (not formal certification)"
    observed_evidence: str
    expected_condition: str
    verdict: FindingVerdict
    explanation: str
    suggested_correction: str
    method: FindingMethod
    status: EpistemicStatus = EpistemicStatus.VERIFIED


class FeatureCheckResult(BaseModel):
    """Result of one cross-modal feature correspondence check."""

    check_id: str
    name: str
    verdict: Verdict
    status: EpistemicStatus = EpistemicStatus.VERIFIED
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_strong_check: bool = False
    is_contradiction: bool = False
    summary: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class CorrespondenceReport(BaseModel):
    """Complete pair-level cross-modal correspondence result."""

    variant: str
    overall_verdict: Verdict
    decisive: bool
    checks: list[FeatureCheckResult] = Field(default_factory=list)
    lateral_matches: list[dict[str, Any]] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    scale_used: float | None = None
    scale_source: str = "UNIT_DEFAULT"


class UnifiedEngineeringRepresentation(BaseModel):
    """Top-level unified representation combining all available modalities."""

    query: str | None = None
    visual: VisualObservation | None = None
    cad_2d: TwoDRepresentation | None = None
    cad_3d: ThreeDRepresentation | None = None
    verification_findings: list[VerificationFinding] = Field(default_factory=list)
    correspondence: CorrespondenceReport | None = None
    evidence_chain: list[EvidenceItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
