"""Dump and parse complete Table of Contents from pages 6 to 12."""

import json
from pathlib import Path

with open("data/processed/nd_bhatt_audit/front_matter_pages_1_to_20.json", "r", encoding="utf-8") as f:
    pages = json.load(f)

toc_text = ""
for pno in range(6, 13):
    toc_text += f"\n==================== PDF Page {pno} ====================\n"
    toc_text += pages[str(pno)]

with open("data/processed/nd_bhatt_audit/full_toc_pages_6_to_12.txt", "w", encoding="utf-8") as f:
    f.write(toc_text)

print("Saved full_toc_pages_6_to_12.txt")
