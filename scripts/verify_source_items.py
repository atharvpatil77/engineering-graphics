"""Inspect exact source text from N.D. Bhatt for the 8 target verification items."""

import json
from pathlib import Path
import pymupdf

PDF_PATH = Path("data/sources/nd_bhatt/engineering_drawing_nd_bhatt.pdf")
doc = pymupdf.open(str(PDF_PATH))

def get_page_text(pdf_pno: int) -> str:
    if 1 <= pdf_pno <= len(doc):
        return f"=== PDF Page {pdf_pno} (Printed ~{pdf_pno-14}) ===\n" + doc[pdf_pno - 1].get_text()
    return ""

def verify_all_items():
    # 1. Involute of a Circle: PDF pages 138-141 (printed pp. 124-127)
    p_involute = get_page_text(138) + "\n" + get_page_text(139) + "\n" + get_page_text(140)

    # 2. Suspended Solids: PDF pages 295-300 (printed pp. 281-286)
    p_suspended = get_page_text(295) + "\n" + get_page_text(296) + "\n" + get_page_text(297) + "\n" + get_page_text(298)

    # 3. Lines & Pencils: PDF pages 27-30 (Ch 1 pencils pp. 13-16) and PDF pages 49-54 (Ch 3 lines pp. 35-40)
    p_lines = get_page_text(27) + "\n" + get_page_text(28) + "\n" + get_page_text(49) + "\n" + get_page_text(50) + "\n" + get_page_text(51)

    # 4. Projection Symbol: PDF pages 187-192 (Ch 8 symbol pp. 173-178)
    p_symbol = get_page_text(187) + "\n" + get_page_text(188) + "\n" + get_page_text(189) + "\n" + get_page_text(190) + "\n" + get_page_text(191)

    # 5. Planes HT/VT: PDF pages 272-278 (Ch 12 pp. 258-264)
    p_planes = get_page_text(272) + "\n" + get_page_text(273) + "\n" + get_page_text(274) + "\n" + get_page_text(275)

    # 6. Conics / Cone Sections: PDF pages 115-118 (Ch 6 pp. 101-104) and PDF pages 340-345 (Ch 14 pp. 326-331)
    p_conics = get_page_text(115) + "\n" + get_page_text(116) + "\n" + get_page_text(340) + "\n" + get_page_text(341) + "\n" + get_page_text(342)

    # 7. Isometric Scale: PDF pages 432-436 (Ch 17 pp. 418-422)
    p_iso = get_page_text(432) + "\n" + get_page_text(433) + "\n" + get_page_text(434)

    # 8. Developments: PDF pages 366-370 (Ch 15 pp. 352-356)
    p_dev = get_page_text(366) + "\n" + get_page_text(367) + "\n" + get_page_text(368)

    dumps = {
        "1_involute": p_involute,
        "2_suspended": p_suspended,
        "3_lines_pencils": p_lines,
        "4_projection_symbol": p_symbol,
        "5_planes_ht_vt": p_planes,
        "6_conics_angles": p_conics,
        "7_isometric_scale": p_iso,
        "8_developments_taxonomy": p_dev
    }

    out_file = Path("data/processed/nd_bhatt_audit/verification_source_dumps.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(dumps, f, indent=2)

    print(f"Dumped verification sources to {out_file}")

if __name__ == "__main__":
    verify_all_items()
