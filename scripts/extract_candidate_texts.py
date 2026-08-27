"""Script to extract and inspect exact text sections from N.D. Bhatt PDF for candidate generation."""

import json
import re
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
OUTPUT_DIR = Path("data/processed/nd_bhatt_audit")

def search_and_extract_topics():
    doc = pymupdf.open(str(PDF_PATH))

    # We want to extract specific page ranges
    # Ch 6: pp. 117-164 (Conics, Cycloids, Involutes, Spirals, Helix)
    # Ch 10: pp. 209-260 (Straight Lines, Trapezoid method)
    # Ch 11: pp. 261-270 (Auxiliary Planes)
    # Ch 13: pp. 285-336 (Projections of Solids, Suspended solids)
    # Ch 15: pp. 365-394 (Development of Surfaces: Prisms, Cylinders, Pyramids, Cones, Transition pieces)
    # Ch 16: pp. 395-430 (Intersection of Surfaces)
    # Ch 20: pp. 525-552 (Reading Orthographic Views / Missing Lines)

    # Let's write a function to search for text keywords and return page numbers and text snippets
    targets = {
        "p0_involute_circle": {"keywords": ["involute of a circle", "involute"], "ch_hint": 6},
        "p0_involute_polygon": {"keywords": ["involute of a triangle", "involute of a square", "involute of a polygon", "involute of a regular"], "ch_hint": 6},
        "p0_dev_prisms": {"keywords": ["development of lateral surface of a prism", "development of prism", "parallel-line"], "ch_hint": 15},
        "p0_dev_cylinders": {"keywords": ["development of cylinder", "development of lateral surface of a cylinder"], "ch_hint": 15},
        "p0_dev_cones": {"keywords": ["development of cone", "development of lateral surface of a cone", "R/L"], "ch_hint": 15},
        "p0_dev_pyramids": {"keywords": ["development of pyramid", "development of lateral surface of a pyramid"], "ch_hint": 15},
        "p1_epicycloid_hypocycloid": {"keywords": ["epicycloid", "hypocycloid", "generating circle", "directing circle"], "ch_hint": 6},
        "p1_helix": {"keywords": ["helix", "helical curve", "pitch of the helix"], "ch_hint": 6},
        "p1_trapezoid_line": {"keywords": ["trapezoid method", "trapezium", "auxiliary plane method", "true length of a line"], "ch_hint": 10},
        "p1_auxiliary_oblique": {"keywords": ["successive auxiliary planes", "edge-view of a plane", "true shape of a plane figure"], "ch_hint": 11},
        "p1_suspended_solid": {"keywords": ["freely suspended", "centre of gravity", "suspended from a point"], "ch_hint": 13},
        "p1_intersection_cutting_plane": {"keywords": ["cutting-plane method", "line of intersection", "penetrating", "interpenetration"], "ch_hint": 16},
        "p1_missing_lines_views": {"keywords": ["missing lines", "missing views", "reading of orthographic views", "blue-print"], "ch_hint": 20},
    }

    extracted_snippets = {}

    for name, target in targets.items():
        found = []
        for pno in range(len(doc)):
            text = doc[pno].get_text()
            matches = [kw for kw in target["keywords"] if re.search(rf"\b{re.escape(kw)}\b", text, re.IGNORECASE)]
            if len(matches) >= 1:
                # Extract figures on this page
                figs = re.findall(r"(?:FIG|Fig|Figure)\.?\s*[0-9]+[\-\.][0-9]+[a-zA-Z]?", text)
                found.append({
                    "pdf_page": pno + 1,
                    "matched_keywords": matches,
                    "figures": list(set(figs)),
                    "snippet": text[:800].replace("\n", " ")
                })
        extracted_snippets[name] = found[:6]

    with open(OUTPUT_DIR / "target_search_results.json", "w", encoding="utf-8") as f:
        json.dump(extracted_snippets, f, indent=2)

    print(f"Target extraction search completed for {len(targets)} topics.")
    doc.close()

if __name__ == "__main__":
    search_and_extract_topics()
