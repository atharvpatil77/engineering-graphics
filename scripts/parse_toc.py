"""Parse and reconstruct the full chapter list and printed Table of Contents from N.D. Bhatt."""

import json
import re
from pathlib import Path

INPUT_FILE = Path("data/processed/nd_bhatt_audit/front_matter_pages_1_to_20.json")
OUTPUT_FILE = Path("data/processed/nd_bhatt_audit/reconstructed_toc.json")

def parse_toc():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        pages = json.load(f)

    full_toc_text = ""
    toc_pages = []
    for pno, text in pages.items():
        if "Table of Contents" in text or "CONTENTS" in text.upper():
            toc_pages.append(int(pno))
            full_toc_text += f"\n=== PDF Page {pno} ===\n" + text

    # Extract all chapters mentioned in the book
    # In Bhatt TOC, chapters are typically "Chapter 1", "Chapter 2", ... or listed with roman numerals/numbers
    print(f"TOC found across PDF pages: {toc_pages}")

    with open(OUTPUT_FILE.with_suffix(".txt"), "w", encoding="utf-8") as f:
        f.write(full_toc_text)

    print("Saved reconstructed TOC text.")

if __name__ == "__main__":
    parse_toc()
