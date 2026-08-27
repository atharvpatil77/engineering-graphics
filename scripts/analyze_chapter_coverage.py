"""Comprehensive chapter analyzer and knowledge base comparator for N.D. Bhatt."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
OUTPUT_DIR = Path("data/processed/nd_bhatt_audit")
KNOWLEDGE_DIR = Path("data/knowledge")

CHAPTER_DEFINITIONS = [
    {"ch": 1, "title": "Drawing Instruments and Their Uses", "relevance": "B", "reason": "Basic drafting equipment, line pencils, compasses; mostly introductory manual tooling."},
    {"ch": 2, "title": "Sheet Layout and Sketching", "relevance": "B", "reason": "Standard sheet margins, title blocks, grid layouts; useful for conventions."},
    {"ch": 3, "title": "Lines, Lettering and Dimensioning", "relevance": "A", "reason": "Directly relevant (Module 1): BIS line conventions, dimensioning systems (aligned vs unidirectional), lettering standards."},
    {"ch": 4, "title": "Scales", "relevance": "A", "reason": "Directly relevant (Module 1): Plain, diagonal, vernier, comparative, scale of chords, RF calculation."},
    {"ch": 5, "title": "Geometrical Construction", "relevance": "A", "reason": "Directly relevant (Module 1): Bisecting, line division, regular polygons, tangents, arcs."},
    {"ch": 6, "title": "Curves Used in Engineering Practice", "relevance": "A", "reason": "Directly relevant (Module 1): Conics (ellipse, parabola, hyperbola), cycloids, epicycloids, hypocycloids, involutes, spirals, helix."},
    {"ch": 7, "title": "Loci of Points", "relevance": "B", "reason": "Kinematic mechanisms (slider-crank, 4-bar); covered in some university EG syllabi, elective in ES-BTM101."},
    {"ch": 8, "title": "Orthographic Projection", "relevance": "A", "reason": "Directly relevant (Module 2): Theory of projection, 1st vs 3rd angle projection, reference planes, BIS symbols."},
    {"ch": 9, "title": "Projections of Points", "relevance": "A", "reason": "Directly relevant (Module 2): Points in 4 quadrants, HP/VP distances, projectors."},
    {"ch": 10, "title": "Projections of Straight Lines", "relevance": "A", "reason": "Directly relevant (Module 2): True length, inclinations (theta, phi), apparent angles (alpha, beta), traces (HT, VT), trapezoid method."},
    {"ch": 11, "title": "Projections on Auxiliary Planes", "relevance": "A", "reason": "Directly relevant (Module 2/3): Auxiliary vertical/inclined planes, true length by auxiliary plane, point-view and edge-view."},
    {"ch": 12, "title": "Projections of Planes", "relevance": "A", "reason": "Directly relevant (Module 3): Oblique planes, surface inclinations, traces of planes, true shape."},
    {"ch": 13, "title": "Projections of Solids", "relevance": "A", "reason": "Directly relevant (Module 4): Polyhedra, solids of revolution, axis inclined to HP/VP, 2-stage/3-stage tilting, spheres in contact."},
    {"ch": 14, "title": "Sections of Solids", "relevance": "A", "reason": "Directly relevant (Module 5): Section planes (AIP, AVP, horizontal, vertical), true shape of section, hatching standards."},
    {"ch": 15, "title": "Development of Surfaces", "relevance": "A", "reason": "Directly relevant (Module 5): Parallel-line, radial-line, triangulation, approximate methods for prisms, cylinders, cones, pyramids."},
    {"ch": 16, "title": "Intersection of Surfaces", "relevance": "B", "reason": "Interpenetration of solids (cylinder-cylinder, cone-cylinder, prism-prism); advanced mechanical drafting, often elective."},
    {"ch": 17, "title": "Isometric Projection", "relevance": "A", "reason": "Directly relevant (Module 5): Isometric scale, isometric view vs projection, box method, 4-center ellipse method."},
    {"ch": 18, "title": "Oblique Projection", "relevance": "B", "reason": "Cavalier and cabinet projections; secondary topic in descriptive geometry."},
    {"ch": 19, "title": "Perspective Projection", "relevance": "B", "reason": "Visual-ray and vanishing-point methods; architectural/advanced drafting."},
    {"ch": 20, "title": "Orthographic Reading and Conversion of Views", "relevance": "A", "reason": "Directly relevant (Exam / Practice): Missing lines/views, 3D pictorial to 2D orthographic conversion."},
    {"ch": 21, "title": "Centroid and Moment of Inertia", "relevance": "C", "reason": "Outside core EG syllabus; belongs to Engineering Mechanics / Strength of Materials."},
    {"ch": 22, "title": "Nomography", "relevance": "C", "reason": "Outside core EG syllabus; empirical graphical computation."},
    {"ch": 23, "title": "Screw Threads", "relevance": "B", "reason": "Machine Drawing topic (V-threads, square, ACME, metric, conventional thread representation)."},
    {"ch": 24, "title": "Screwed Fastenings", "relevance": "B", "reason": "Machine Drawing topic (Bolts, nuts, studs, locking arrangements, washers)."},
    {"ch": 25, "title": "Riveted Joints and Welded Joints", "relevance": "C", "reason": "Machine Drawing & Structural design topic; outside introductory Plane & Solid EG."},
    {"ch": 26, "title": "Computer Aided Drafting (AutoCAD)", "relevance": "B", "reason": "CAD software commands (AutoCAD 2D/3D); digital capability context."},
    {"ch": 27, "title": "Index / Appendices", "relevance": "C", "reason": "Reference index and historical exam question papers."},
]

def load_all_existing_kus():
    kus = []
    for ku_file in KNOWLEDGE_DIR.glob("**/knowledge_units.jsonl"):
        with open(ku_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    kus.append(json.loads(line))
    return kus

def analyze_bhatt_and_compare():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(PDF_PATH))
    existing_kus = load_all_existing_kus()

    print(f"Loaded {len(existing_kus)} existing production KnowledgeUnits.")

    # Search for chapter boundaries in PDF
    # We can detect page headers like "[Ch. 1", "[Ch. 10", "Art. 10-1]" or chapter titles
    chapter_stats = []

    for ch_def in CHAPTER_DEFINITIONS:
        ch_num = ch_def["ch"]
        ch_title = ch_def["title"]
        rel = ch_def["relevance"]
        reason = ch_def["reason"]

        # Find all pages belonging to this chapter
        ch_pages = []
        ch_figures = []
        ch_problems = []
        total_text_len = 0

        for pno in range(len(doc)):
            text = doc[pno].get_text()
            # Look for chapter markers: e.g., "[Ch. X", "Ch. X]", "CHAPTER X"
            if re.search(rf"(?:\[Ch\.\s*{ch_num}\b|Ch\.\s*{ch_num}\]|^CHAPTER\s+{ch_num}\b)", text, re.IGNORECASE | re.MULTILINE):
                ch_pages.append(pno + 1)
                total_text_len += len(text)
                figs = re.findall(rf"(?:(?:FIG|Fig|Figure)\.?\s*{ch_num}[\-\.][0-9]+[a-zA-Z]?)", text)
                probs = re.findall(rf"(?:(?:Problem|Example|Exercise)\s*{ch_num}[\-\.][0-9]+)", text, re.IGNORECASE)
                ch_figures.extend(figs)
                ch_problems.extend(probs)

        # Unique figures and problems
        unique_figs = sorted(list(set(ch_figures)))
        unique_probs = sorted(list(set(ch_problems)))

        # Find matching existing KUs
        matched_kus = []
        for ku in existing_kus:
            # Check module mapping or topic matching
            ku_id = ku["id"]
            ku_title = ku["title"]
            ku_content = ku["content"]

            # Match keywords
            # Ch 3 -> Lines, Lettering, Dimensioning (M1)
            # Ch 4 -> Scales (M1)
            # Ch 5 -> Geometrical construction (M1)
            # Ch 6 -> Conics, Cycloids, Involutes (M1)
            # Ch 8 -> Orthographic projection theory (M2)
            # Ch 9 -> Points (M2)
            # Ch 10 -> Lines (M2)
            # Ch 11 -> Auxiliary planes (M2/M3)
            # Ch 12 -> Planes (M3)
            # Ch 13 -> Solids (M4)
            # Ch 14 -> Sections of Solids (M5)
            # Ch 15 -> Development of Surfaces (M5)
            # Ch 17 -> Isometric Projection (M5)
            # Ch 20 -> Conversion of Views (M2/M5)

            match = False
            if ch_num in (1, 2, 3) and any(w in ku_title.lower() or w in ku_content.lower() for w in ["line type", "dimension", "lettering", "bisect", "drawing sheet"]):
                match = True
            elif ch_num == 4 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["scale", "representative fraction", "diagonal scale", "vernier"]):
                match = True
            elif ch_num == 5 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["bisect", "perpendicular", "divide a line", "polygon", "pentagon", "hexagon", "tangent", "arc"]):
                match = True
            elif ch_num == 6 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["ellipse", "parabola", "hyperbola", "cycloid", "involute", "conic", "eccentricity"]):
                match = True
            elif ch_num in (8, 9) and any(w in ku_title.lower() or w in ku_content.lower() for w in ["first angle", "third angle", "quadrant", "projection of point", "reference plane", "ground line"]):
                match = True
            elif ch_num == 10 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["straight line", "true length", "traces", "horizontal trace", "vertical trace", "inclined to both"]):
                match = True
            elif ch_num == 11 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["auxiliary plane", "auxiliary vertical", "auxiliary inclined"]):
                match = True
            elif ch_num == 12 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["projection of plane", "plane lamina", "oblique plane", "perpendicular to vp", "inclined to hp"]):
                match = True
            elif ch_num == 13 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["projection of solid", "prism", "pyramid", "cylinder", "cone", "tetrahedron", "axis inclined", "sphere"]):
                match = True
            elif ch_num == 14 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["section of solid", "sectional view", "cutting plane", "true shape of section", "hatching"]):
                match = True
            elif ch_num == 15 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["development of surface", "radial line", "parallel line", "development of prism", "development of cone"]):
                match = True
            elif ch_num == 17 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["isometric projection", "isometric view", "isometric scale", "isometric axes", "four-centre"]):
                match = True
            elif ch_num == 20 and any(w in ku_title.lower() or w in ku_content.lower() for w in ["missing view", "orthographic reading", "pictorial to orthographic"]):
                match = True

            if match:
                matched_kus.append({"id": ku_id, "title": ku_title, "module": ku.get("module_id")})

        coverage_status = "NOT COVERED"
        if len(matched_kus) >= 5:
            coverage_status = "WELL COVERED"
        elif len(matched_kus) > 0:
            coverage_status = "PARTIALLY COVERED"
        elif rel == "C":
            coverage_status = "OUT OF SCOPE"

        stat = {
            "chapter_num": ch_num,
            "chapter_title": ch_title,
            "relevance_category": rel,
            "relevance_reason": reason,
            "pdf_pages_count": len(ch_pages),
            "pdf_page_range": f"{min(ch_pages)}-{max(ch_pages)}" if ch_pages else "N/A",
            "unique_figures_detected": len(unique_figs),
            "sample_figures": unique_figs[:10],
            "unique_problems_detected": len(unique_probs),
            "sample_problems": unique_probs[:8],
            "coverage_status": coverage_status,
            "matched_kus_count": len(matched_kus),
            "matched_kus": matched_kus
        }
        chapter_stats.append(stat)

    with open(OUTPUT_DIR / "chapter_coverage_analysis.json", "w", encoding="utf-8") as f:
        json.dump(chapter_stats, f, indent=2)

    print(f"Chapter coverage analysis written for all {len(chapter_stats)} chapters.")
    doc.close()

if __name__ == "__main__":
    analyze_bhatt_and_compare()
