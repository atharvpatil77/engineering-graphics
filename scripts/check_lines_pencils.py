"""Dump exact text of lines, line thickness, and pencil grades from Bhatt."""

import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
print("=== PENCILS (PDF Page 27-28) ===")
print(doc[26].get_text())
print(doc[27].get_text())

print("=== LINES & THICKNESS (PDF Page 49-51) ===")
print(doc[48].get_text())
print(doc[49].get_text())
print(doc[50].get_text())
