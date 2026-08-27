"""Search for projection symbol in Chapter 8 of N.D. Bhatt."""

import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
for pno in range(180, 203):
    text = doc[pno].get_text()
    if "symbol" in text.lower() or "frustum" in text.lower() or "first-angle" in text.lower():
        print(f"=== PDF Page {pno + 1} ===")
        for l in text.splitlines():
            if any(k in l.lower() for k in ["symbol", "frustum", "cone", "d=", "d1", "d2"]):
                print("  ", l)
