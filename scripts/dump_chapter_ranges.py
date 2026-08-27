"""Extract specific chapter text for high-fidelity KnowledgeUnit extraction."""

import json
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
OUTPUT_DIR = Path("data/processed/nd_bhatt_audit")

def extract_chapter_ranges():
    doc = pymupdf.open(str(PDF_PATH))

    ranges = {
        "ch15_developments": (365, 395),
        "ch06_curves": (115, 155),
        "ch10_lines_trapezoid": (209, 235),
        "ch11_auxiliary": (261, 271),
        "ch13_solids_suspended": (285, 315),
        "ch16_intersections": (395, 415),
        "ch20_missing_views": (525, 545),
    }

    results = {}
    for name, (start_p, end_p) in ranges.items():
        text_by_page = {}
        for pno in range(start_p - 1, min(end_p, len(doc))):
            text_by_page[pno + 1] = doc[pno].get_text()
        results[name] = text_by_page

    with open(OUTPUT_DIR / "extracted_chapters_text.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Extracted text for all target chapter ranges.")
    doc.close()

if __name__ == "__main__":
    extract_chapter_ranges()
