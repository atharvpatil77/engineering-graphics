"""Inspect text of pages 1 to 15 to find all TOC pages and chapter listings."""

import json

with open("data/processed/nd_bhatt_audit/front_matter_pages_1_to_20.json", "r", encoding="utf-8") as f:
    pages = json.load(f)

for pno, text in sorted(pages.items(), key=lambda x: int(x[0])):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    first_few = " | ".join(lines[:6])
    print(f"PDF Page {pno:2s} ({len(text):4d} chars): {first_few[:120]}")
