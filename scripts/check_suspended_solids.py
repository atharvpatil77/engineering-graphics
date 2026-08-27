"""Display text of PDF pages 295 to 298 for suspended solids."""

import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
for pno in [295, 296, 297, 298]:
    print(f"\n--- PDF Page {pno} ---")
    print(doc[pno - 1].get_text())
