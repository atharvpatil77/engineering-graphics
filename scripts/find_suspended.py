"""Search for suspended solids in Chapter 13 of N.D. Bhatt."""

import re
import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
for pno in range(280, 335):
    text = doc[pno].get_text()
    if "suspended" in text.lower() or "centre of gravity" in text.lower():
        print(f"=== PDF Page {pno + 1} ===")
        lines = [l for l in text.splitlines() if any(k in l.lower() for k in ["suspended", "gravity", "centre", "center", "h/4", "problem"])]
        for line in lines:
            print("  ", line)
