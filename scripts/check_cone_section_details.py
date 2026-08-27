"""Dump cone sectioning from Bhatt pages 343-348."""

import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
for pno in range(343, 349):
    print(f"=== PDF Page {pno} (Printed ~{pno-14}) ===")
    print(doc[pno-1].get_text())
