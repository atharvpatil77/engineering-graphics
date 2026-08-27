"""Dump exact cone sectioning angle text from Bhatt Chapter 14."""

import pymupdf

doc = pymupdf.open("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
print("=== CH 14 CONE SECTIONING (PDF Pages 340-343) ===")
print(doc[339].get_text())
print(doc[340].get_text())
print(doc[341].get_text())
