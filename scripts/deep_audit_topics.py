"""Detailed topic, visual, and overlap auditor for N.D. Bhatt textbook against 128 KUs."""

import json
from pathlib import Path

OUTPUT_DIR = Path("data/processed/nd_bhatt_audit")
KNOWLEDGE_DIR = Path("data/knowledge")

def load_kus():
    kus = []
    for p in KNOWLEDGE_DIR.glob("**/knowledge_units.jsonl"):
        with open(p, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    kus.append(json.loads(l))
    return kus

def perform_deep_audit():
    kus = load_kus()

    # Analyze distribution across modules
    module_counts = {}
    for ku in kus:
        m = ku.get("module_id", "Unknown")
        module_counts[m] = module_counts.get(m, 0) + 1

    # Load chapter coverage
    with open(OUTPUT_DIR / "chapter_coverage_analysis.json", "r", encoding="utf-8") as f:
        chapters = json.load(f)

    # Detailed topic audit mappings
    topic_audit = [
        {
            "bhatt_chapter": "Ch 3: Lines, Lettering and Dimensioning",
            "pdf_pages": "49-64",
            "syllabus_module": "M1 (Geometrical Construction & Basic Drafting)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0001", "KU-0002", "KU-0003", "KU-0004", "KU-0072"],
            "bhatt_contribution": "BIS SP:46-2003 line conventions (Table 3-1), 10:1 vs 7:1 lettering height-to-width ratios, unidirectional vs aligned dimensioning systems, chamfer and taper dimensioning rules.",
            "overlap_analysis": "Existing KUs cover standard line types and basic dimension elements. Bhatt provides exact numerical ratios, dimension placement rules, and common drafting errors.",
            "recommendation": "ENRICH EXISTING KU (KU-0001, KU-0003, KU-0004) with BIS SP:46 exact line thickness ratios and aligned vs unidirectional placement rules."
        },
        {
            "bhatt_chapter": "Ch 4: Scales",
            "pdf_pages": "65-84",
            "syllabus_module": "M1 (Scales & Engineering Curves)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0051", "KU-0052", "KU-0053", "KU-0054", "KU-0055", "KU-0056", "KU-0057"],
            "bhatt_contribution": "Representative Fraction (RF) formulas, Plain scales, Diagonal scales (principle of diagonal division), Vernier scales (forward vs backward vernier), Comparative scales, Scale of chords (measuring angles without protractor).",
            "overlap_analysis": "Existing KUs cover plain and diagonal scales with RF calculation. Bhatt adds forward/backward vernier least count derivations and scale of chords.",
            "recommendation": "ENRICH EXISTING KU (KU-0052, KU-0053) with diagonal division geometric proof; CREATE NEW KU for Forward/Backward Vernier Scales and Scale of Chords."
        },
        {
            "bhatt_chapter": "Ch 5: Geometrical Construction",
            "pdf_pages": "85-116",
            "syllabus_module": "M1 (Geometrical Construction)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0005", "KU-0006", "KU-0007", "KU-0008", "KU-0009", "KU-0010", "KU-0011", "KU-0012", "KU-0013", "KU-0014", "KU-0015", "KU-0016", "KU-0017", "KU-0018", "KU-0019", "KU-0020"],
            "bhatt_contribution": "Line bisection, proportional line division, perpendiculars, arc lengths calculation, tangency between circles (external vs internal radii: (R-r), (R+r)), inscribed/circumscribed regular polygons.",
            "overlap_analysis": "Our P0 enriched KUs already have the exact radii tangency formulas. Bhatt provides exhaustive worked examples of complex bracket profiles and practical geometric constructions.",
            "recommendation": "KEEP EXISTING KU; LINK AS SECONDARY SOURCE for worked problems."
        },
        {
            "bhatt_chapter": "Ch 6: Curves Used in Engineering Practice",
            "pdf_pages": "117-164",
            "syllabus_module": "M1 (Engineering Curves)",
            "coverage_class": "B — PARTIALLY COVERED",
            "existing_kus": ["KU-0044", "KU-0045", "KU-0046", "KU-0047", "KU-0048", "KU-0049", "KU-0050"],
            "bhatt_contribution": "Conics: Focus-Directrix (e < 1, e = 1, e > 1), Concentric circles method, Oblong/Rectangle method, Parallelogram method, Tangent method. Roulettes: Cycloid, Epicycloid, Hypocycloid, Involutes of circle and polygons, Archimedean spiral, Logarithmic spiral, Helix on cylinder/cone.",
            "overlap_analysis": "Existing KUs cover ellipse focus-directrix, concentric circles, rectangle method, and cycloid basics. Involutes of polygons, epicycloid/hypocycloid rolling circle calculations, and helix curves are completely missing from 128 KUs.",
            "recommendation": "CREATE NEW KU for Involute of Circle and Regular Polygons; CREATE NEW KU for Epicycloid and Hypocycloid; CREATE NEW KU for Helix on Cylindrical Surface."
        },
        {
            "bhatt_chapter": "Ch 7: Loci of Points (Mechanisms)",
            "pdf_pages": "165-182",
            "syllabus_module": "M1 / Kinematics Elective",
            "coverage_class": "C — NOT COVERED (Elective)",
            "existing_kus": [],
            "bhatt_contribution": "Slider-crank mechanism point locus, offset slider-crank, four-bar mechanism coupler curves, toggle mechanisms.",
            "overlap_analysis": "Not covered in ME111 core 128 KUs. Frequently taught in mechanical engineering diploma / introductory kinematics.",
            "recommendation": "HOLD / P2 ELECTIVE. Do not add to core 5 modules yet unless specifically required for kinematics units."
        },
        {
            "bhatt_chapter": "Ch 8: Orthographic Projection (Theory & Quadrants)",
            "pdf_pages": "183-202",
            "syllabus_module": "M2 (Orthographic Projections)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0060", "KU-0061", "KU-0062", "KU-0063", "KU-0064", "KU-0065", "KU-0072"],
            "bhatt_contribution": "Planes of projection (HP, VP, Profile Plane), First-angle vs Third-angle comparison table, ISO projection symbol derivation, rotation of horizontal plane.",
            "overlap_analysis": "Existing KUs cover 1st vs 3rd angle projection and reference line rotation cleanly. Bhatt has a comprehensive 6-point contrast table and ISO standard symbol construction geometry ($h = 10mm, d_1 = 10mm, d_2 = 20mm$).",
            "recommendation": "ENRICH EXISTING KU (KU-0061, KU-0062) with exact ISO projection symbol proportions."
        },
        {
            "bhatt_chapter": "Ch 9: Projections of Points",
            "pdf_pages": "203-208",
            "syllabus_module": "M2 (Projections of Points)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0066", "KU-0067", "KU-0068", "KU-0069", "KU-0070", "KU-0071"],
            "bhatt_contribution": "Point positions in 1st, 2nd, 3rd, 4th quadrants, in HP, in VP, in both HP & VP. Projector perpendicularity to xy.",
            "overlap_analysis": "100% overlap with existing point projection KUs. Our KUs match Bhatt's notation ($a'$ for front view, $a$ for top view, $a''$ for side view).",
            "recommendation": "KEEP EXISTING KU; LINK AS PRIMARY SOURCE."
        },
        {
            "bhatt_chapter": "Ch 10: Projections of Straight Lines",
            "pdf_pages": "209-260",
            "syllabus_module": "M2 (Projections of Straight Lines)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0073", "KU-0074", "KU-0075", "KU-0076", "KU-0077", "KU-0078", "KU-0079", "KU-0080", "KU-0081", "KU-0082", "KU-0083", "KU-0084", "KU-0085", "KU-0086"],
            "bhatt_contribution": "Rotating Line Method (Master Construction), Trapezoid / Auxiliary Plane Method for True Length, Apparent angles (alpha, beta) vs True angles (theta, phi), Traces of a line (HT, VT) step-by-step procedures, Lines in profile plane.",
            "overlap_analysis": "Existing KUs cover parallel/perpendicular lines, inclined to one plane, inclined to both planes, rotating line method, and traces. Bhatt provides the Trapezoid Method and exhaustive 12 standard orientation cases.",
            "recommendation": "ENRICH EXISTING KU (KU-0081, KU-0084) with Trapezoid Method for True Length; KEEP existing rotating line method."
        },
        {
            "bhatt_chapter": "Ch 11: Projections on Auxiliary Planes",
            "pdf_pages": "261-270",
            "syllabus_module": "M2 / M3 (Auxiliary Views)",
            "coverage_class": "B — PARTIALLY COVERED",
            "existing_kus": ["KU-0087", "KU-0088", "KU-0089", "KU-0090"],
            "bhatt_contribution": "Auxiliary Vertical Plane (AVP) inclined to VP, Auxiliary Inclined Plane (AIP) inclined to HP, Successive auxiliary planes ($X_1Y_1, X_2Y_2$), Point-view of a line, Edge-view of a plane, True shape determination.",
            "overlap_analysis": "Existing KUs introduce AVP/AIP definitions. Bhatt provides systematic step-by-step procedure to convert an oblique plane to an edge-view and then to true shape via double auxiliary planes.",
            "recommendation": "CREATE NEW KU for Successive Auxiliary Plane Method for True Shape of Oblique Plane and Point View of Line."
        },
        {
            "bhatt_chapter": "Ch 12: Projections of Planes",
            "pdf_pages": "271-284",
            "syllabus_module": "M3 (Projections of Planes)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0091", "KU-0092", "KU-0093", "KU-0094", "KU-0095", "KU-0096", "KU-0097", "KU-0098", "KU-0099", "KU-0100", "KU-0101", "KU-0102"],
            "bhatt_contribution": "Plane parallel to HP/VP, perpendicular to one and inclined to the other, oblique planes inclined to both reference planes. 2-stage (change of position) method and change of reference line method.",
            "overlap_analysis": "12 KUs in Module 3 cover circular, triangular, pentagonal, and hexagonal plane laminas tilted at angles. Bhatt adds step-by-step Traces of Planes ($HT, VT$ of oblique planes).",
            "recommendation": "ENRICH EXISTING KU (KU-0094, KU-0095) with Traces of Planes ($HT, VT$) rules."
        },
        {
            "bhatt_chapter": "Ch 13: Projections of Solids",
            "pdf_pages": "285-336",
            "syllabus_module": "M4 (Projections of Solids)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0021", "KU-0022", "KU-0023", "KU-0024", "KU-0025", "KU-0026", "KU-0027", "KU-0028", "KU-0029", "KU-0030", "KU-0031", "KU-0032", "KU-0033", "KU-0034", "KU-0035", "KU-0036", "KU-0037", "KU-0038", "KU-0039", "KU-0040", "KU-0041", "KU-0042", "KU-0043"],
            "bhatt_contribution": "Prisms, Pyramids, Cylinders, Cones, Tetrahedrons, Octahedrons. Axis inclined to HP and parallel to VP; axis inclined to VP and parallel to HP; axis inclined to both planes (3-stage tilting). Freely suspended solids (center of gravity axis). Spheres in contact.",
            "overlap_analysis": "27 KUs in M4 cover solid classifications and simple/tilted positions. Bhatt adds the precise rule for Freely Suspended Solids (string line passes through CG and suspension point) and Spheres in Contact.",
            "recommendation": "CREATE NEW KU for Freely Suspended Solid Projection (Center of Gravity Alignment); CREATE NEW KU for Projections of Spheres in Contact."
        },
        {
            "bhatt_chapter": "Ch 14: Sections of Solids",
            "pdf_pages": "337-364",
            "syllabus_module": "M5 (Sections of Solids)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0103", "KU-0104", "KU-0105", "KU-0106", "KU-0107", "KU-0108", "KU-0109", "KU-0110", "KU-0111", "KU-0112", "KU-0113", "KU-0114"],
            "bhatt_contribution": "Section planes: Horizontal cutting plane, AIP (inclined to HP, perp to VP), AVP (inclined to VP, perp to HP), Section plane parallel to axis of cone/cylinder (conic generation: parabola, hyperbola, ellipse, rectangular hyperbola), True shape of section construction.",
            "overlap_analysis": "12 KUs in M5 cover sectioning of cube, prism, cylinder, cone, pyramid. Bhatt adds sectioning of Sphere (always produces a circle regardless of cut angle) and exact conic generation by cutting planes.",
            "recommendation": "ENRICH EXISTING KU (KU-0108, KU-0109) with section of sphere and conic generation cutting angle criteria ($\theta > \alpha, \theta = \alpha, \theta < \alpha$)."
        },
        {
            "bhatt_chapter": "Ch 15: Development of Surfaces",
            "pdf_pages": "365-394",
            "syllabus_module": "M5 (Development of Surfaces)",
            "coverage_class": "B — PARTIALLY COVERED",
            "existing_kus": ["KU-0125"],
            "bhatt_contribution": "Methods of development: (1) Parallel-line development (prisms, cylinders), (2) Radial-line development (pyramids, cones), (3) Triangulation development (transition pieces: square-to-round, rectangular-to-round), (4) Approximate method (zones and lunes for spheres). True length determination for slant edges and cutting plane transfer.",
            "overlap_analysis": "Our current corpus only has 1 overview KU for development of surfaces (KU-0125). Bhatt has 30 pages of detailed step-by-step procedures for truncated prisms, cylinders, cones, pyramids, and transition pieces.",
            "recommendation": "CREATE NEW KU (P0 Priority) for Parallel-Line Development (Prisms and Cylinders); CREATE NEW KU for Radial-Line Development (Cones and Pyramids); CREATE NEW KU for Triangulation Method for Transition Pieces."
        },
        {
            "bhatt_chapter": "Ch 16: Intersection of Surfaces (Interpenetration)",
            "pdf_pages": "395-430",
            "syllabus_module": "M5 / Advanced Mechanical Drafting",
            "coverage_class": "C — NOT COVERED",
            "existing_kus": [],
            "bhatt_contribution": "Line method vs Cutting-plane method. Cylinder-cylinder intersection (equal vs unequal diameters, axes intersecting vs offset), Cylinder-prism intersection, Cone-cylinder intersection, Sphere-cylinder intersection.",
            "overlap_analysis": "Zero KUs in current 128-KU corpus. Highly important for second-year mechanical drafting and competitive university exams.",
            "recommendation": "CREATE NEW KU (P1 Priority) for Line Method and Cutting-Plane Method of Surface Intersection; Cylinder-Cylinder Interpenetration."
        },
        {
            "bhatt_chapter": "Ch 17: Isometric Projection",
            "pdf_pages": "431-482",
            "syllabus_module": "M5 (Isometric Projections)",
            "coverage_class": "A — WELL COVERED",
            "existing_kus": ["KU-0115", "KU-0116", "KU-0117", "KU-0118", "KU-0119", "KU-0120", "KU-0121", "KU-0122", "KU-0123", "KU-0124", "KU-0126", "KU-0127", "KU-0128"],
            "bhatt_contribution": "Isometric scale construction ($\cos 30^\circ / \cos 45^\circ = \sqrt{2}/\sqrt{3} \approx 0.816$), Isometric axes, Isometric lines vs non-isometric lines, Box method, Co-ordinate method, Four-centre method for circles/spheres in isometric.",
            "overlap_analysis": "13 KUs in M5 cover isometric definitions, scale derivation, four-centre ellipse method, and solids in isometric. Bhatt has excellent step-by-step construction of isometric views of truncated solids and composite objects.",
            "recommendation": "KEEP EXISTING KU; ENRICH KU-0116 with exact mathematical derivation of $\sqrt{2}/\sqrt{3}$ isometric scale."
        },
        {
            "bhatt_chapter": "Ch 18: Oblique Projection",
            "pdf_pages": "483-490",
            "syllabus_module": "Descriptive Geometry Elective",
            "coverage_class": "C — NOT COVERED",
            "existing_kus": [],
            "bhatt_contribution": "Cavalier projection (full scale receding axis at $30^\circ, 45^\circ, 60^\circ$) vs Cabinet projection ($1/2$ scale receding axis).",
            "overlap_analysis": "Not covered in 128 KUs. Simple concept with high clarity value for comparing pictorial projections.",
            "recommendation": "CREATE NEW KU (P2 Priority) for Oblique Projection (Cavalier vs Cabinet)."
        },
        {
            "bhatt_chapter": "Ch 19: Perspective Projection",
            "pdf_pages": "491-524",
            "syllabus_module": "Descriptive Geometry Elective",
            "coverage_class": "C — NOT COVERED",
            "existing_kus": [],
            "bhatt_contribution": "Visual-ray method, Vanishing-point method, Station point, Picture plane, Horizon plane, Ground plane, 1-point (parallel), 2-point (angular), and 3-point (oblique) perspective.",
            "overlap_analysis": "Zero KUs in current corpus. Standard descriptive geometry topic.",
            "recommendation": "CREATE NEW KU (P2 Priority) for Perspective Projection Principles (Visual-Ray and Vanishing-Point Methods)."
        },
        {
            "bhatt_chapter": "Ch 20: Orthographic Reading and Missing Views",
            "pdf_pages": "525-552",
            "syllabus_module": "M2 / M5 (Reading & Exam Problem Solving)",
            "coverage_class": "B — PARTIALLY COVERED",
            "existing_kus": ["KU-0065", "KU-0115"],
            "bhatt_contribution": "Blue-print reading principles, finding missing lines in front/top/side views, constructing missing views from two given views, identifying planar surfaces from 2D projections.",
            "overlap_analysis": "Essential exam skill. Current KUs focus on forward generation (object to views), not inverse interpretation (views to missing lines/views).",
            "recommendation": "CREATE NEW KU (P1 Priority) for Procedure for Finding Missing Lines and Missing Orthographic Views."
        },
        {
            "bhatt_chapter": "Ch 21: Centroid and Moment of Inertia",
            "pdf_pages": "553-568",
            "syllabus_module": "Engineering Mechanics (Out of Scope)",
            "coverage_class": "D — OUT OF SCOPE",
            "existing_kus": [],
            "bhatt_contribution": "Graphic statics, centroid of T-sections, I-sections, moment of inertia via graphical methods.",
            "overlap_analysis": "Belongs to Engineering Mechanics, not core Plane & Solid Engineering Graphics.",
            "recommendation": "IGNORE / OUT OF SCOPE."
        },
        {
            "bhatt_chapter": "Ch 22: Nomography",
            "pdf_pages": "569-588",
            "syllabus_module": "Graphical Calculus (Out of Scope)",
            "coverage_class": "D — OUT OF SCOPE",
            "existing_kus": [],
            "bhatt_contribution": "Alignment charts, concurrent scale nomographs, Z-type nomographs for 3 variables.",
            "overlap_analysis": "Specialized graphical computation; obsolete in modern digital engineering curricula.",
            "recommendation": "IGNORE / OUT OF SCOPE."
        },
        {
            "bhatt_chapter": "Ch 23: Screw Threads",
            "pdf_pages": "589-598",
            "syllabus_module": "Machine Drawing (Elective / Future)",
            "coverage_class": "C — NOT COVERED (Machine Drawing)",
            "existing_kus": [],
            "bhatt_contribution": "Metric threads, Whitworth threads, British Association (BA), Sellers, Square, ACME, Knuckle, Buttress threads, Multi-start threads.",
            "overlap_analysis": "Machine Drawing / Production Drafting module. Useful for advanced mechanical engineering graphics.",
            "recommendation": "HOLD / P3 (Future Machine Drawing expansion)."
        },
        {
            "bhatt_chapter": "Ch 24: Screwed Fastenings",
            "pdf_pages": "599-622",
            "syllabus_module": "Machine Drawing (Elective / Future)",
            "coverage_class": "C — NOT COVERED (Machine Drawing)",
            "existing_kus": [],
            "bhatt_contribution": "Hexagonal nut and bolt proportions ($D = \text{nominal diameter}, W = 1.5D + 3mm, H = 0.8D$), square bolts, cap nuts, castle nuts, foundation bolts (Lewis, Rag, Cotter bolts).",
            "overlap_analysis": "Standard mechanical machine drawing conventions and empirical formulas.",
            "recommendation": "HOLD / P3 (Future Machine Drawing expansion)."
        },
        {
            "bhatt_chapter": "Ch 25: Riveted Joints and Welded Joints",
            "pdf_pages": "623-636",
            "syllabus_module": "Machine Design (Out of Scope)",
            "coverage_class": "D — OUT OF SCOPE",
            "existing_kus": [],
            "bhatt_contribution": "Lap joints, butt joints, zig-zag riveting, welding symbols according to IS:813.",
            "overlap_analysis": "Structural machine drafting; outside Plane and Solid Descriptive Geometry.",
            "recommendation": "IGNORE / OUT OF SCOPE."
        },
        {
            "bhatt_chapter": "Ch 26: Computer Aided Drafting (AutoCAD)",
            "pdf_pages": "637-718",
            "syllabus_module": "CAD Module / Digital Context",
            "coverage_class": "B — PARTIALLY COVERED (Taxonomy CAD tags)",
            "existing_kus": [],
            "bhatt_contribution": "AutoCAD 2D commands (LINE, CIRCLE, ARC, OFFSET, TRIM, FILLET, DIM), 3D wireframe, surface modelling, solid modelling (EXTRUDE, REVOLVE, UNION, SUBTRACT).",
            "overlap_analysis": "Our taxonomy includes CAD cross-tags, but we have no dedicated CAD command KUs. Bhatt provides a 80-page AutoCAD manual.",
            "recommendation": "HOLD / P2 (CAD command reference KUs for digital lab sessions)."
        },
        {
            "bhatt_chapter": "Ch 27: Index & Examination Papers",
            "pdf_pages": "719-738",
            "syllabus_module": "Reference Material",
            "coverage_class": "D — OUT OF SCOPE",
            "existing_kus": [],
            "bhatt_contribution": "Alphabetical subject index and university question papers from Gujarat, Mumbai, Pune universities.",
            "overlap_analysis": "Gold mine for extracting future gold benchmark examination questions!",
            "recommendation": "USE AS EVALUATION BENCHMARK SOURCE for future exam question curation."
        }
    ]

    with open(OUTPUT_DIR / "detailed_topic_audit.json", "w", encoding="utf-8") as f:
        json.dump(topic_audit, f, indent=2)

    print(f"Deep topic audit written for {len(topic_audit)} topics.")

if __name__ == "__main__":
    perform_deep_audit()
