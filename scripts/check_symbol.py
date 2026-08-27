"""Dump projection symbol text from Bhatt Art 8-8."""

import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
print("=== Art 8-8 (PDF Page 190-192) ===")
print(doc[189].get_text())
print(doc[190].get_text())
print(doc[191].get_text())
