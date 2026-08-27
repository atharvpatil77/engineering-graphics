"""Dump isometric scale derivation from Bhatt Art 17-2."""

import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
print("=== ISOMETRIC SCALE ART 17-2 (PDF Page 433-435) ===")
print(doc[432].get_text())
print(doc[433].get_text())
print(doc[434].get_text())
