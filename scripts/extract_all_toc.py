"""Extract all Table of Contents pages from N.D. Bhatt."""

import json
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
OUTPUT_DIR = Path("data/processed/nd_bhatt_audit")

def get_all_toc_pages():
    doc = pymupdf.open(str(PDF_PATH))
    full_toc = {}

    # Check pages 1-20
    for pno in range(20):
        text = doc[pno].get_text()
        full_toc[pno + 1] = text

    with open(OUTPUT_DIR / "front_matter_pages_1_to_20.json", "w", encoding="utf-8") as f:
        json.dump(full_toc, f, indent=2)

    print("Exported pages 1 to 20.")
    doc.close()

if __name__ == "__main__":
    get_all_toc_pages()
