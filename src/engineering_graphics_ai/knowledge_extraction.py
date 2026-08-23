"""Curated knowledge extraction for Engineering Graphics source documents.

This module converts known ingestion pages into validated KnowledgeUnit records.

For the prototype, extraction is deterministic and source-grounded:
we only create knowledge units for pages whose content supports a clear
concept or procedure.
"""

from __future__ import annotations

import json
from pathlib import Path

from engineering_graphics_ai.dataset.knowledge_schema import (
    KnowledgeType,
    KnowledgeUnit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INGESTION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ingestion_prototype"
)

KNOWLEDGE_ROOT = PROJECT_ROOT / "data" / "knowledge"


LECTURE_2_DOCUMENT_ID = "s3-b-lecture2-geometrical-construction"
LECTURE_10_DOCUMENT_ID = "s3-b-lecture10-projection-of-solids"


def load_ingestion_document(document_id: str) -> dict:
    """Load a processed ingestion JSON document."""
    path = INGESTION_ROOT / f"{document_id}.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Ingestion document not found: {path}"
        )

    return json.loads(path.read_text(encoding="utf-8"))


def get_page(document: dict, page_number: int) -> dict:
    """Return a specific page from an ingestion document."""
    for page in document.get("pages", []):
        if page.get("page_number") == page_number:
            return page

    raise ValueError(
        f"Page {page_number} not found in "
        f"{document.get('document_id')}"
    )


def make_unit(
    *,
    unit_id: str,
    page: dict,
    knowledge_type: KnowledgeType,
    title: str,
    content: str,
    topic_id: str,
    key_concepts: list[str] | None = None,
    procedure_steps: list[str] | None = None,
    common_mistakes: list[str] | None = None,
) -> KnowledgeUnit:
    """Create a KnowledgeUnit using provenance from an ingestion page."""

    return KnowledgeUnit(
        id=unit_id,
        knowledge_type=knowledge_type,
        title=title,
        content=content,
        module_id=page["module_id"],
        topic_id=topic_id,
        subtopic_id=page.get("subtopic_id"),
        key_concepts=key_concepts or [],
        procedure_steps=procedure_steps or [],
        common_mistakes=common_mistakes or [],
        visual_reference=page.get("visual_reference"),
        source_id=page["source_id"],
        document_id=page["document_id"],
        content_unit_id=page["content_unit_id"],
        page_number=page["page_number"],
        source_url=page.get("source_url"),
    )


def extract_lecture_2() -> list[KnowledgeUnit]:
    """Extract curated knowledge units from Lecture 2."""

    document = load_ingestion_document(LECTURE_2_DOCUMENT_ID)

    units: list[KnowledgeUnit] = []

    # ------------------------------------------------------------------
    # Page 8 — Point
    # ------------------------------------------------------------------

    page = get_page(document, 8)

    units.append(
        make_unit(
            unit_id="KU-0001",
            page=page,
            knowledge_type=KnowledgeType.DEFINITION,
            title="Point",
            content=(
                "A point is a theoretical location that has neither "
                "width, height, nor depth. It describes an exact "
                "location in space and is represented in technical "
                "drawing as a small cross made of dashes."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "point",
                "location",
                "space",
                "technical drawing",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 9 — Uses of a point
    # ------------------------------------------------------------------

    page = get_page(document, 9)

    units.append(
        make_unit(
            unit_id="KU-0002",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Uses of a Point",
            content=(
                "A point is used to mark locations of centers and loci, "
                "as well as intersections, ends, and middle positions "
                "of geometric entities."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "point",
                "center",
                "locus",
                "intersection",
                "endpoint",
                "middle",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 10 — Line
    # ------------------------------------------------------------------

    page = get_page(document, 10)

    units.append(
        make_unit(
            unit_id="KU-0003",
            page=page,
            knowledge_type=KnowledgeType.DEFINITION,
            title="Line",
            content=(
                "A line is a geometric primitive that has length and "
                "direction, but no thickness. It may be straight, "
                "curved, or a combination of these. Lines can have "
                "relationships or conditions such as parallel, "
                "intersecting, and tangent. A line may have a specific "
                "or non-specific length. A ray is a straight line that "
                "extends to infinity from a specified point."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "line",
                "geometric primitive",
                "length",
                "direction",
                "straight line",
                "curved line",
                "parallel",
                "intersecting",
                "tangent",
                "ray",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 11 — Relationship of line to line/arc
    # ------------------------------------------------------------------

    page = get_page(document, 11)

    units.append(
        make_unit(
            unit_id="KU-0004",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Relationship of One Line to Another Line or Arc",
            content=(
                "The geometric construction topic considers the "
                "relationship of one line to another line or arc."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "line",
                "arc",
                "geometric relationship",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 12 — Bisecting a line
    # ------------------------------------------------------------------

    page = get_page(document, 12)

    units.append(
        make_unit(
            unit_id="KU-0005",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Bisecting a Line",
            content=(
                "A line can be bisected by a geometric construction "
                "that locates its midpoint."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "bisect",
                "line",
                "midpoint",
            ],
            procedure_steps=[
                "Construct the required geometry for the line.",
                "Locate the midpoint of the line.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 13 — Dividing a line into equal parts
    # ------------------------------------------------------------------

    page = get_page(document, 13)

    units.append(
        make_unit(
            unit_id="KU-0006",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Dividing a Line into Equal Parts",
            content=(
                "A line can be divided into equal parts by using an "
                "auxiliary line and parallel construction lines."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "equal division",
                "line construction",
                "auxiliary line",
                "parallel lines",
                "equal parts",
            ],
            procedure_steps=[
                "Draw line MO at a convenient angle, preferably an "
                "acute angle, from point M.",
                "From M along MO, mark equal divisions of a convenient "
                "length.",
                "Draw the required joining line.",
                "Draw lines parallel to the joining line through the "
                "remaining division points on MO.",
                "Use the intersections of these parallel lines with "
                "the given line to obtain equal divisions.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 14 — Tangent condition
    # ------------------------------------------------------------------

    page = get_page(document, 14)

    units.append(
        make_unit(
            unit_id="KU-0007",
            page=page,
            knowledge_type=KnowledgeType.DEFINITION,
            title="Planar Tangent Condition",
            content=(
                "A planar tangent condition exists when two geometric "
                "forms meet at a single point and do not intersect."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "tangent",
                "tangent condition",
                "single point",
                "geometric forms",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 15 — Tangent points
    # ------------------------------------------------------------------

    page = get_page(document, 15)

    units.append(
        make_unit(
            unit_id="KU-0008",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Locating Tangent Points on Circles and Arcs",
            content=(
                "Geometric construction can be used to locate tangent "
                "points on circles and arcs."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "tangent point",
                "circle",
                "arc",
                "tangency",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 16 — Arc tangent to a line
    # ------------------------------------------------------------------

    page = get_page(document, 16)

    units.append(
        make_unit(
            unit_id="KU-0009",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Drawing an Arc Tangent to a Given Point on a Line",
            content=(
                "Given a line AB and tangent point T, an arc can be "
                "constructed tangent to the line at T."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "tangent",
                "arc",
                "line AB",
                "tangent point",
                "perpendicular",
                "radius",
            ],
            procedure_steps=[
                "Given line AB and tangent point T.",
                "Construct a line perpendicular to AB through T.",
                "Locate the center of the arc on the perpendicular line "
                "using the required radius.",
                "Set the compass to the required radius.",
                "Draw the arc so that it is tangent to the line through T.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 17 — Arc tangent to two lines
    # ------------------------------------------------------------------

    page = get_page(document, 17)

    units.append(
        make_unit(
            unit_id="KU-0010",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Drawing an Arc Tangent to Two Lines",
            content=(
                "An arc can be constructed so that it is tangent to "
                "two given lines."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "arc",
                "tangent",
                "two lines",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 18 — Arc tangent to line and arc
    # ------------------------------------------------------------------

    page = get_page(document, 18)

    units.append(
        make_unit(
            unit_id="KU-0011",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Drawing an Arc Tangent to a Line and an Arc",
            content=(
                "An arc can be constructed tangent to a line and an "
                "arc, considering cases where the given entities "
                "intersect or do not intersect."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "arc",
                "line",
                "tangent",
                "intersecting case",
                "non-intersecting case",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 19 — Regular polygon construction
    # ------------------------------------------------------------------

    page = get_page(document, 19)

    units.append(
        make_unit(
            unit_id="KU-0012",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Construction of a Regular Polygon of Given Length",
            content=(
                "A regular polygon can be constructed when the given "
                "side length AB is known."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "regular polygon",
                "given length",
                "side length",
                "semicircle",
                "division points",
            ],
            procedure_steps=[
                "Draw a line of length AB.",
                "With A as centre and radius AB, draw a semicircle.",
                "Divide the semicircle into the required number of sides.",
                "Draw a line joining A with the appropriate division point.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 20 — Regular polygon, continuation
    # ------------------------------------------------------------------

    page = get_page(document, 20)

    units.append(
        make_unit(
            unit_id="KU-0013",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Regular Polygon Construction by Inscribed Circle or Arc Method",
            content=(
                "The regular polygon construction can be completed "
                "using the inscribed-circle method or the arc method."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "regular polygon",
                "perpendicular bisector",
                "circumference",
                "inscribed circle method",
                "arc method",
            ],
            procedure_steps=[
                "Locate O from the perpendicular bisectors of A2 and AB.",
                "Draw a circle with centre O and radius OA.",
                "Using length A2, mark the required points on the circumference.",
                "Alternatively, use the arc method from the appropriate centre.",
                "Repeat the construction for the remaining polygon points.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 21 — General polygon method
    # ------------------------------------------------------------------

    page = get_page(document, 21)

    units.append(
        make_unit(
            unit_id="KU-0014",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="General Method of Drawing Any Polygon",
            content=(
                "A general construction method can be used to obtain "
                "regular polygons such as a square, pentagon, hexagon, "
                "heptagon, and octagon from a given side length."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "polygon",
                "square",
                "pentagon",
                "hexagon",
                "heptagon",
                "octagon",
                "given side length",
            ],
            procedure_steps=[
                "Draw AB equal to the given polygon side length.",
                "At B, draw BP perpendicular to AB and equal to AB.",
                "Draw straight line AP.",
                "With B as centre and radius AB, draw the required arc.",
                "Use the perpendicular bisector of AB to locate the required construction points.",
                "Construct circles with the corresponding centres and radii.",
                "Inscribe the required regular polygons in the respective circles.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 22 — Circle inside polygon
    # ------------------------------------------------------------------

    page = get_page(document, 22)

    units.append(
        make_unit(
            unit_id="KU-0015",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Inscribing a Circle Inside a Regular Polygon",
            content=(
                "A circle can be inscribed inside a regular polygon by "
                "bisecting two adjacent internal angles and using the "
                "intersection to locate the centre."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "regular polygon",
                "inscribed circle",
                "angle bisector",
                "perpendicular",
                "radius",
            ],
            procedure_steps=[
                "Bisect two adjacent internal angles of the polygon.",
                "Locate their intersection at O.",
                "From O, draw a perpendicular to one side of the polygon.",
                "Use the perpendicular distance as the radius.",
                "Draw the circle with O as centre.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 23 — Polygon inside circle
    # ------------------------------------------------------------------

    page = get_page(document, 23)

    units.append(
        make_unit(
            unit_id="KU-0016",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Inscribing a Regular Polygon in a Circle",
            content=(
                "A regular polygon of a specified number of sides can "
                "be inscribed in a circle."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "regular polygon",
                "circle",
                "diameter",
                "equal divisions",
                "polygon side",
            ],
            procedure_steps=[
                "Draw the circle with diameter AB.",
                "Divide AB into n equal parts.",
                "Number the division points.",
                "With A and B as centres and radius AB, draw arcs intersecting at P.",
                "Draw line P2 and extend it to meet the circle at C.",
                "Use AC as the length of the polygon side.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 24 — Equal circles inside polygon
    # ------------------------------------------------------------------

    page = get_page(document, 24)

    units.append(
        make_unit(
            unit_id="KU-0017",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Equal Circles Inside a Regular Polygon",
            content=(
                "Equal circles can be arranged inside a regular polygon "
                "so that each circle touches one side of the polygon "
                "and two other circles."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "regular polygon",
                "equal circles",
                "angle bisectors",
                "inscribed circle",
            ],
            procedure_steps=[
                "Draw bisectors of the polygon angles.",
                "Locate their intersection at O.",
                "Divide the polygon into corresponding triangles.",
                "Inscribe a circle in each triangle.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 25 — Alternate equal-circle construction
    # ------------------------------------------------------------------

    page = get_page(document, 25)

    units.append(
        make_unit(
            unit_id="KU-0018",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Equal Circles Touching Adjacent Polygon Sides",
            content=(
                "Equal circles can be arranged inside a regular polygon "
                "so that each circle touches two adjacent sides and two "
                "of the other circles."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "regular polygon",
                "equal circles",
                "perpendicular bisector",
                "quadrilateral",
            ],
            procedure_steps=[
                "Draw perpendicular bisectors of the polygon sides.",
                "Use them to obtain the required quadrilaterals.",
                "Inscribe a circle inside each quadrilateral.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 26 — Circle touching three lines
    # ------------------------------------------------------------------

    page = get_page(document, 26)

    units.append(
        make_unit(
            unit_id="KU-0019",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Circle Touching Three Inclined Lines",
            content=(
                "A circle can be constructed tangent to three lines "
                "inclined to each other but not forming a triangle."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "circle",
                "tangent",
                "three lines",
                "angle bisector",
                "perpendicular",
                "radius",
            ],
            procedure_steps=[
                "Consider the three given lines.",
                "Draw the bisectors of two angles.",
                "Locate their intersection at O.",
                "From O, draw a perpendicular to one of the lines.",
                "Use the perpendicular distance OP as the radius.",
                "Draw the desired circle with O as centre.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 27 — Equal circles outside polygon
    # ------------------------------------------------------------------

    page = get_page(document, 27)

    units.append(
        make_unit(
            unit_id="KU-0020",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Equal Circles Outside a Regular Polygon",
            content=(
                "Equal circles can be constructed outside a regular "
                "polygon so that each circle touches one side of the "
                "polygon and two other circles."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "regular polygon",
                "equal circles",
                "angle bisector",
                "external construction",
            ],
            procedure_steps=[
                "Draw bisectors of two adjacent angles.",
                "Produce the bisectors outside the polygon.",
                "Draw a circle touching the extended bisectors and the side.",
                "Repeat the construction for the other sides.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 28 — Arc tangent to two arcs
    # ------------------------------------------------------------------

    page = get_page(document, 28)

    units.append(
        make_unit(
            unit_id="KU-0021",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Constructing an Arc Tangent to Two Given Arcs",
            content=(
                "An arc of a given radius can be constructed tangent to "
                "two given arcs when the centres of the given arcs lie "
                "inside the required tangent arc."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "tangent arc",
                "given arcs",
                "radius",
                "construction arcs",
                "tangent points",
            ],
            procedure_steps=[
                "Identify the centres C and D of the given arcs.",
                "Draw construction arcs from C and D using the required radius differences.",
                "Use their intersection as the centre of the required tangent arc.",
                "Draw the required arc with the specified radius.",
                "Locate the tangent points T1 and T2.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 29 — Open belt
    # ------------------------------------------------------------------

    page = get_page(document, 29)

    units.append(
        make_unit(
            unit_id="KU-0022",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Line Tangents to Two Circles — Open Belt",
            content=(
                "The open-belt construction determines common external "
                "tangents to two circles of given radii."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "two circles",
                "open belt",
                "external tangent",
                "radii",
                "tangent line",
            ],
            procedure_steps=[
                "With P as centre, draw an arc with radius equal to R - R1.",
                "Locate the midpoint M of OP.",
                "With M as centre, draw the required semicircle.",
                "Locate the intersection T between the semicircle and the construction circle.",
                "Draw PT and extend it to locate T1.",
                "Draw OT2 parallel to PT1.",
                "The line T1T2 is the required tangent.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 30 — Crossed belt
    # ------------------------------------------------------------------

    page = get_page(document, 30)

    units.append(
        make_unit(
            unit_id="KU-0023",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Line Tangents to Two Circles — Crossed Belt",
            content=(
                "The crossed-belt construction determines common "
                "internal tangents to two circles."
            ),
            topic_id="M1-T01",
            key_concepts=[
                "two circles",
                "crossed belt",
                "internal tangent",
                "radii",
                "tangent line",
            ],
            procedure_steps=[
                "With P as centre, draw an arc with radius equal to R + R1.",
                "Through O, draw a tangent to this arc.",
                "Draw line PT cutting the circle at T1.",
                "Through O, draw OT2 parallel to PT1.",
                "The line T1T2 is the required tangent.",
            ],
        )
    )

    return units


def extract_lecture_10() -> list[KnowledgeUnit]:
    """Extract curated knowledge units from Lecture 10."""

    document = load_ingestion_document(LECTURE_10_DOCUMENT_ID)

    units: list[KnowledgeUnit] = []

    # ------------------------------------------------------------------
    # Page 2 — Solids
    # ------------------------------------------------------------------

    page = get_page(document, 2)

    units.append(
        make_unit(
            unit_id="KU-0024",
            page=page,
            knowledge_type=KnowledgeType.DEFINITION,
            title="Solids",
            content=(
                "A solid is a three-dimensional object having length, "
                "breadth and thickness and bounded by surfaces that may "
                "be plane, curved, or a combination of both. Solids are "
                "classified mainly as polyhedra and solids of revolution."
            ),
            topic_id="M4-T01",
            key_concepts=[
                "solid",
                "three-dimensional object",
                "polyhedron",
                "solid of revolution",
                "plane surface",
                "curved surface",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 3 — Five regular polyhedra
    # ------------------------------------------------------------------

    page = get_page(document, 3)

    units.append(
        make_unit(
            unit_id="KU-0025",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Five Regular Polyhedra",
            content=(
                "The five regular polyhedra are tetrahedron, cube or "
                "hexahedron, octahedron, dodecahedron and icosahedron. "
                "A tetrahedron has four equal equilateral triangular "
                "faces. A cube has six equal square faces. An octahedron "
                "has eight equal equilateral triangular faces. A "
                "dodecahedron has twelve equal regular pentagonal faces. "
                "An icosahedron has twenty equal equilateral triangular "
                "faces."
            ),
            topic_id="M4-T01",
            key_concepts=[
                "tetrahedron",
                "cube",
                "hexahedron",
                "octahedron",
                "dodecahedron",
                "icosahedron",
                "regular polyhedra",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 4 — Prism
    # ------------------------------------------------------------------

    page = get_page(document, 4)

    units.append(
        make_unit(
            unit_id="KU-0026",
            page=page,
            knowledge_type=KnowledgeType.DEFINITION,
            title="Prism",
            content=(
                "A prism is a polyhedron formed by two equal parallel "
                "regular polygonal end faces connected by side faces. "
                "The side faces are either rectangles or parallelograms."
            ),
            topic_id="M4-T02",
            key_concepts=[
                "prism",
                "polyhedron",
                "parallel faces",
                "polygonal end faces",
                "rectangular side faces",
                "parallelogram side faces",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 5 — Pyramid
    # ------------------------------------------------------------------

    page = get_page(document, 5)

    units.append(
        make_unit(
            unit_id="KU-0027",
            page=page,
            knowledge_type=KnowledgeType.DEFINITION,
            title="Pyramid and Its Terminology",
            content=(
                "A pyramid is a polyhedron having a plane surface as its "
                "base and a number of triangular side faces meeting at "
                "a point called the vertex or apex. The axis is the "
                "imaginary line connecting the apex and the center of "
                "the base. The triangular side faces are called inclined "
                "or slant faces."
            ),
            topic_id="M4-T03",
            key_concepts=[
                "pyramid",
                "base",
                "triangular side faces",
                "vertex",
                "apex",
                "axis",
                "slant face",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 7 — Solids of revolution
    # ------------------------------------------------------------------

    page = get_page(document, 7)

    units.append(
        make_unit(
            unit_id="KU-0028",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Solids of Revolution",
            content=(
                "A solid of revolution is generated when a plane figure "
                "is revolved about one of its sides. The lecture gives "
                "the cylinder, cone and sphere as examples of solids of "
                "revolution."
            ),
            topic_id="M4-T04",
            key_concepts=[
                "solid of revolution",
                "revolution",
                "cylinder",
                "cone",
                "sphere",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 8 — Truncated and frustum solids
    # ------------------------------------------------------------------

    page = get_page(document, 8)

    units.append(
        make_unit(
            unit_id="KU-0029",
            page=page,
            knowledge_type=KnowledgeType.DEFINITION,
            title="Truncated and Frustum of Solids",
            content=(
                "When prisms, pyramids or cylinders are cut by cutting "
                "planes, the lower portion of the solid without its top "
                "portion is referred to as a truncated or frustum form "
                "of the solid."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "truncated solid",
                "frustum",
                "prism",
                "pyramid",
                "cylinder",
                "cutting plane",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Pages 9–12 — Visibility
    # ------------------------------------------------------------------

    page = get_page(document, 9)

    units.append(
        make_unit(
            unit_id="KU-0030",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Visibility in Orthographic Views",
            content=(
                "When drawing orthographic views of an object, visible "
                "details are shown as visible outlines while hidden "
                "details are represented by dashed lines. The rules of "
                "visibility are applied separately to the top, front "
                "and side views."
            ),
            topic_id="M5-T01",
            key_concepts=[
                "visibility",
                "orthographic views",
                "visible lines",
                "hidden lines",
                "dashed lines",
            ],
        )
    )

    page = get_page(document, 10)

    units.append(
        make_unit(
            unit_id="KU-0031",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Visibility in Top View",
            content=(
                "In the top view, the highest portions of the object are "
                "visible. For the frustum of a pentagonal pyramid shown "
                "in the lecture, the upper pentagonal face is completely "
                "visible and its edges are represented by full lines."
            ),
            topic_id="M5-T01",
            key_concepts=[
                "top view",
                "highest portion",
                "visible edges",
                "full lines",
                "frustum of pentagonal pyramid",
            ],
        )
    )

    page = get_page(document, 11)

    units.append(
        make_unit(
            unit_id="KU-0032",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Visibility in Front View",
            content=(
                "In the front view, the faces lying toward the front "
                "observer are visible. The visible corners and their "
                "corresponding edges are therefore shown by full lines."
            ),
            topic_id="M5-T01",
            key_concepts=[
                "front view",
                "front faces",
                "visible corners",
                "visible edges",
                "full lines",
            ],
        )
    )

    page = get_page(document, 12)

    units.append(
        make_unit(
            unit_id="KU-0033",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Visibility in Side View",
            content=(
                "In the side view, the faces lying on the corresponding "
                "side are visible. The visible corners and their "
                "corresponding edges are represented by full lines, "
                "while edges that are hidden are represented according "
                "to the visibility rules."
            ),
            topic_id="M5-T01",
            key_concepts=[
                "side view",
                "visible side faces",
                "visible edges",
                "hidden edges",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 13 — Positions of solids
    # ------------------------------------------------------------------

    page = get_page(document, 13)

    units.append(
        make_unit(
            unit_id="KU-0034",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Positions of Solids",
            content=(
                "Solids may be placed on HP in different positions "
                "depending on how the axis of the solid is oriented "
                "with respect to HP, VP or both. The axis may be "
                "perpendicular to HP or VP, parallel to one reference "
                "plane and inclined to the other, or inclined to both "
                "reference planes."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "position of solid",
                "HP",
                "VP",
                "axis",
                "perpendicular",
                "parallel",
                "inclined",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 14 — Axis perpendicular to HP
    # ------------------------------------------------------------------

    page = get_page(document, 14)

    units.append(
        make_unit(
            unit_id="KU-0035",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Axis Perpendicular to HP",
            content=(
                "When a solid is placed on HP with its axis perpendicular "
                "to HP, its base lies on HP. This is the simplest "
                "position of a solid. In the top view, the base is "
                "projected according to its shape."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "axis perpendicular to HP",
                "base on HP",
                "simple position",
                "top view",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 18 — Axis perpendicular to VP
    # ------------------------------------------------------------------

    page = get_page(document, 18)

    units.append(
        make_unit(
            unit_id="KU-0036",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Axis Perpendicular to VP",
            content=(
                "When a solid is placed with its axis perpendicular to "
                "VP, its base is perpendicular to HP and parallel to VP. "
                "Therefore, in the front view, the base is projected in "
                "its true shape."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "axis perpendicular to VP",
                "base perpendicular to HP",
                "base parallel to VP",
                "front view",
                "true shape",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 22 — Axis inclined to HP and parallel to VP
    # ------------------------------------------------------------------

    page = get_page(document, 22)

    units.append(
        make_unit(
            unit_id="KU-0037",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Axis Inclined to HP and Parallel to VP",
            content=(
                "When a solid is placed on HP with its axis inclined to "
                "HP, the portion of the solid that rests on HP depends "
                "on the type of solid. For a prism, the solid may rest "
                "on one of its base elements while its axis is inclined "
                "to HP and remains parallel to VP."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "axis inclined to HP",
                "axis parallel to VP",
                "resting condition",
                "prism",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Pages 23–25 — Edge on HP
    # ------------------------------------------------------------------

    page = get_page(document, 23)

    units.append(
        make_unit(
            unit_id="KU-0038",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Solid Resting on an Edge of Base on HP",
            content=(
                "When a solid is required to rest with an edge of its "
                "base on HP, it is initially placed in the simple "
                "position with its base on HP. The orientation is "
                "selected so that the required base edge is perpendicular "
                "to VP, or to the XY line in the top view, before the "
                "front view is tilted to obtain the required inclination."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "edge of base on HP",
                "simple position",
                "base on HP",
                "edge perpendicular to VP",
                "XY line",
                "tilting",
            ],
            procedure_steps=[
                "Place the solid initially with its base on HP.",
                "Orient the required base edge perpendicular to VP.",
                "Draw the initial top and front views.",
                "Tilt the appropriate front view about the required resting edge.",
                "Redraw the view in the inclined position.",
            ],
        )
    )

    page = get_page(document, 25)

    units.append(
        make_unit(
            unit_id="KU-0039",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Tilting the Front View for an Inclined Axis",
            content=(
                "When a prism has to rest with an edge of its base on HP "
                "and its axis or base is inclined to HP, the initial "
                "front view is tilted about the edge on which the solid "
                "rests. The required inclination of the axis to HP is "
                "then obtained in the final front view."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "front view",
                "tilting",
                "resting edge",
                "axis inclination",
                "HP",
            ],
            procedure_steps=[
                "Identify the edge on which the solid rests.",
                "Use the initial front view.",
                "Tilt the front view about the resting edge.",
                "Set the axis to the specified inclination to HP.",
                "Project the corresponding final top view.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Pages 27–29 — Corner on HP
    # ------------------------------------------------------------------

    page = get_page(document, 27)

    units.append(
        make_unit(
            unit_id="KU-0040",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Solid Resting on a Corner of Base on HP",
            content=(
                "When a solid rests on one corner of its base on HP, "
                "the two base edges meeting at that corner may make "
                "equal or different inclinations with HP. The solid is "
                "first placed in a suitable simple position and the "
                "appropriate view is subsequently tilted."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "corner of base on HP",
                "base edges",
                "equal inclination",
                "different inclination",
                "tilting",
            ],
        )
    )

    page = get_page(document, 29)

    units.append(
        make_unit(
            unit_id="KU-0041",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Tilting a Solid Resting on a Base Corner",
            content=(
                "For a prism resting on one of the corners of its base "
                "on HP, the initial front view is tilted about the corner "
                "on which the solid rests. The base edge and axis are "
                "then positioned according to the specified inclination "
                "to HP."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "base corner",
                "front view",
                "tilting",
                "axis inclination",
                "base edge",
            ],
            procedure_steps=[
                "Place the solid initially in the simple position.",
                "Identify the base corner that rests on HP.",
                "Tilt the front view about that corner.",
                "Set the required inclination.",
                "Project the final corresponding view.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Pages 31–32 — Pyramid resting conditions
    # ------------------------------------------------------------------

    page = get_page(document, 31)

    units.append(
        make_unit(
            unit_id="KU-0042",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Pyramid Resting on a Triangular Face on HP",
            content=(
                "When a pyramid is required to rest on one of its "
                "triangular faces on HP, it is initially placed with "
                "its base on HP. The appropriate inclined line in the "
                "first front view represents the triangular face that "
                "will become the resting face, and the view is then "
                "tilted to obtain the required position."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "pyramid",
                "triangular face",
                "HP",
                "base on HP",
                "front view",
                "tilting",
            ],
        )
    )

    page = get_page(document, 32)

    units.append(
        make_unit(
            unit_id="KU-0043",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Pyramid Resting on a Slant Edge on HP",
            content=(
                "When a pyramid rests with one of its slant edges on HP, "
                "the two triangular faces containing that slant edge may "
                "make equal or different inclinations with HP. The "
                "required resting position is obtained by appropriately "
                "tilting the views from the initial simple position."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "pyramid",
                "slant edge",
                "HP",
                "triangular faces",
                "equal inclination",
                "different inclination",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 33 — Methods
    # ------------------------------------------------------------------

    page = get_page(document, 33)

    units.append(
        make_unit(
            unit_id="KU-0044",
            page=page,
            knowledge_type=KnowledgeType.CONCEPT,
            title="Methods of Drawing Projections of Solids",
            content=(
                "Two methods are used for drawing projections of solids "
                "in the lecture. The change of position method places "
                "the solid first in a simple position and then tilts it "
                "successively in two or three stages to obtain the final "
                "position. The lecture also introduces the method used "
                "for solids whose axes are inclined to both reference "
                "planes."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "change of position method",
                "simple position",
                "successive tilting",
                "final position",
                "reference planes",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Pages 34–38 — Worked problems
    # ------------------------------------------------------------------

    page = get_page(document, 34)

    units.append(
        make_unit(
            unit_id="KU-0045",
            page=page,
            knowledge_type=KnowledgeType.PROBLEM,
            title="Cube Resting on an Edge on HP",
            content=(
                "A cube of 30 mm side rests with one of its edges on HP. "
                "One of the square faces containing that edge is inclined "
                "at 30 degrees to HP and the resting edge is inclined at "
                "60 degrees to VP. The task is to draw its projections."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "cube",
                "30 mm side",
                "edge on HP",
                "30 degrees to HP",
                "60 degrees to VP",
                "projections",
            ],
        )
    )

    page = get_page(document, 35)

    units.append(
        make_unit(
            unit_id="KU-0046",
            page=page,
            knowledge_type=KnowledgeType.PROBLEM,
            title="Rectangular Pyramid Resting on a Triangular Face",
            content=(
                "Draw the top and front views of a rectangular pyramid "
                "with a 40 x 50 mm base and 70 mm height when it lies on "
                "one of its larger triangular faces on HP. The longer "
                "edge of the base of the triangular face lying on HP is "
                "inclined at 60 degrees to VP in the top view."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "rectangular pyramid",
                "40 x 50 mm base",
                "70 mm height",
                "triangular face",
                "HP",
                "60 degrees to VP",
            ],
        )
    )

    page = get_page(document, 36)

    units.append(
        make_unit(
            unit_id="KU-0047",
            page=page,
            knowledge_type=KnowledgeType.PROBLEM,
            title="Hexagonal Pyramid Resting on a Slant Edge",
            content=(
                "A hexagonal pyramid with base side 25 mm and axis "
                "55 mm long has one of its slant edges on the ground. "
                "A plane containing that edge and the axis is "
                "perpendicular to HP and inclined at 45 degrees to VP. "
                "The projections are to be drawn with the apex nearer "
                "to VP than the base."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "hexagonal pyramid",
                "25 mm base side",
                "55 mm axis",
                "slant edge",
                "45 degrees to VP",
                "apex nearer VP",
            ],
        )
    )

    page = get_page(document, 37)

    units.append(
        make_unit(
            unit_id="KU-0048",
            page=page,
            knowledge_type=KnowledgeType.PROBLEM,
            title="Cone with Generator on HP",
            content=(
                "A cone having a base diameter of 80 mm and height "
                "100 mm lies with one of its generators on HP. Its axis "
                "appears inclined to VP at 40 degrees in the top view. "
                "The task is to draw its top and front views."
            ),
            topic_id="M4-T05",
            key_concepts=[
                "cone",
                "80 mm diameter",
                "100 mm height",
                "generator on HP",
                "axis inclined to VP",
                "40 degrees",
                "top view",
                "front view",
            ],
        )
    )

    page = get_page(document, 38)

    units.append(
        make_unit(
            unit_id="KU-0049",
            page=page,
            knowledge_type=KnowledgeType.PROBLEM,
            title="Cone with Axis Inclined to HP and VP",
            content=(
                "A cone having a base diameter of 60 mm and an axis "
                "80 mm long lies on HP with its axis inclined at 45 "
                "degrees to HP and 30 degrees to VP. The task is to draw "
                "the top and front views."
            ),
            topic_id="M4-T05",
            key_concepts=[
                "cone",
                "60 mm diameter",
                "80 mm axis",
                "45 degrees to HP",
                "30 degrees to VP",
                "top view",
                "front view",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Page 39 — Axis inclined to both reference planes
    # ------------------------------------------------------------------

    page = get_page(document, 39)

    units.append(
        make_unit(
            unit_id="KU-0050",
            page=page,
            knowledge_type=KnowledgeType.PROCEDURE,
            title="Solid with Axis Inclined to Both Reference Planes",
            content=(
                "When the axis of a solid is inclined to both reference "
                "planes, the problem is solved in three stages. The "
                "lecture illustrates the method using a triangular "
                "pyramid initially resting on a side of its base and "
                "then obtaining the required final orientation."
            ),
            topic_id="M4-T06",
            key_concepts=[
                "axis inclined to both reference planes",
                "three stages",
                "triangular pyramid",
                "simple position",
                "final position",
            ],
            procedure_steps=[
                "Place the solid initially in a suitable simple position.",
                "Obtain the required intermediate projection.",
                "Change the position successively to obtain the final orientation.",
            ],
        )
    )

    return units


def write_knowledge_units(
    units: list[KnowledgeUnit],
    output_path: Path,
) -> None:
    """Write validated knowledge units as JSONL."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        for unit in units:
            file.write(
                json.dumps(
                    unit.model_dump(mode="json"),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


def main() -> None:
    """Generate the Lecture 2 and Lecture 10 knowledge datasets."""

    lecture_2_units = extract_lecture_2()

    lecture_2_output_path = (
        KNOWLEDGE_ROOT
        / "lecture2"
        / "knowledge_units.jsonl"
    )

    write_knowledge_units(
        units=lecture_2_units,
        output_path=lecture_2_output_path,
    )

    print(
        f"Wrote {len(lecture_2_units)} knowledge units to:"
        f"\n{lecture_2_output_path}"
    )

    lecture_10_units = extract_lecture_10()

    lecture_10_output_path = (
        KNOWLEDGE_ROOT
        / "lecture10"
        / "knowledge_units.jsonl"
    )

    write_knowledge_units(
        units=lecture_10_units,
        output_path=lecture_10_output_path,
    )

    print(
        f"Wrote {len(lecture_10_units)} knowledge units to:"
        f"\n{lecture_10_output_path}"
    )


if __name__ == "__main__":
    main()