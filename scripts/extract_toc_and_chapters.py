"""Script to extract table of contents and chapter details from N.D. Bhatt PDF."""

import json
import re
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
OUTPUT_DIR = Path("data/processed/nd_bhatt_audit")

def extract_detailed_structure():
    doc = pymupdf.open(str(PDF_PATH))

    # 1. Look for 'CONTENTS' pages in pages 1-20
    contents_text = ""
    toc_pages = []
    for pno in range(min(25, len(doc))):
        text = doc[pno].get_text()
        if "CONTENTS" in text.upper() or "TABLE OF CONTENTS" in text.upper() or "CHAPTER" in text.upper() and ("..." in text or "page" in text.lower()):
            toc_pages.append(pno + 1)
            contents_text += f"\n--- PDF Page {pno + 1} ---\n" + text

    # Write raw TOC text
    with open(OUTPUT_DIR / "raw_toc_text.txt", "w", encoding="utf-8") as f:
        f.write(contents_text)

    # 2. Search for Chapter starts across the entire PDF
    chapters = []
    for pno in range(len(doc)):
        text = doc[pno].get_text()
        # Look for chapter headers like "CHAPTER 1", "CHAPTER 10", "Chapter 5"
        m = re.search(r"(?:CHAPTER|Chapter)\s+([0-9IVXLCDM]+)[\r\n\s\:\.\-]+([^\r\n]+)", text)
        if m:
            chap_num_raw = m.group(1).strip()
            chap_title_raw = m.group(2).strip()
            # Clean up title
            if len(chap_title_raw) > 2 and not chap_title_raw.isdigit():
                # Check if next line has continuation
                lines = [l.strip() for l in text.splitlines() if l.strip()]
                # Find the line index
                full_title = chap_title_raw
                for idx, line in enumerate(lines):
                    if m.group(0).strip() in line or chap_title_raw in line:
                        if idx + 1 < len(lines) and lines[idx + 1].isupper() and len(lines[idx + 1]) > 3:
                            if not re.search(r"(?:SECTION|FIG|PROBLEM|1\-)", lines[idx + 1]):
                                full_title += " " + lines[idx + 1]
                        break
                chapters.append({
                    "pdf_page": pno + 1,
                    "chapter_num": chap_num_raw,
                    "chapter_title": full_title,
                    "page_snippet": text[:400].replace("\n", " ")
                })

    with open(OUTPUT_DIR / "detected_chapters.json", "w", encoding="utf-8") as f:
        json.dump(chapters, f, indent=2)

    print(f"TOC extracted from pages: {toc_pages}")
    print(f"Detected {len(chapters)} chapter heading occurrences across the book.")
    doc.close()

if __name__ == "__main__":
    extract_detailed_structure()
