"""Executes controlled production merge of 13 new Bhatt KUs and 8 enrichments."""

import json
from pathlib import Path
from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeType, KnowledgeUnit
from engineering_graphics_ai.taxonomy import get_module, get_subtopic, get_topic

KNOWLEDGE_DIR = Path("data/knowledge")
PROCESSED_DIR = Path("data/processed")
EVAL_DIR = Path("data/evaluation")

CANDIDATES_FILE = PROCESSED_DIR / "nd_bhatt_candidates.jsonl"
ENRICHMENT_FILE = PROCESSED_DIR / "nd_bhatt_enrichment_candidates.jsonl"
MERGE_MANIFEST_FILE = EVAL_DIR / "nd_bhatt_merge_manifest.json"

ENRICHMENT_UPDATES = {
    "KU-0001": {
        "added_content": " BIS SP:46 (2003) Table 3-1 standardizes line thickness groups enforcing a 2:1 ratio between thick lines (0.5mm or 0.7mm for visible outlines) and thin lines (0.25mm or 0.35mm for dimension, extension, and construction lines). In academic drafting recommendations (Bhatt Art. 1-10 & Table 3-3), pencil grades H/HB are conventionally used for outlines and lettering, while 2H/3H/4H are recommended for construction lines and centerlines.",
        "added_concepts": ["BIS SP:46 (2003) Table 3-1", "2:1 line thickness ratio", "Academic pencil grade recommendations (H/HB vs 2H/3H)"],
        "bhatt_source": "N.D. Bhatt Chapter 1, Section 1-10 (pp. 13-14) and Chapter 3, Section 3-1-1, Table 3-1 (pp. 35-36)",
        "reason": "Adds BIS SP:46 thickness ratio standard and practical pencil grade recommendations."
    },
    "KU-0052": {
        "added_content": " Euclidean Geometric Principle: If horizontal line AB is divided into n equal parts and vertical BC of height h is divided into 10 equal parts, diagonal AC creates similar triangles such that the horizontal intercept at height k (k = 1 to 10) equals (k / 10) × (AB / n), proving fractional sub-division down to 1/100th unit.",
        "added_concepts": ["Similar triangle fractional division proof", "1/100th unit precision"],
        "bhatt_source": "N.D. Bhatt Chapter 4, Section 4-4(2), pp. 55-57, FIG. 4-4",
        "reason": "Provides exact mathematical proof for diagonal sub-division."
    },
    "KU-0061": {
        "added_content": " Identifying Projection Symbols: The ISO/BIS standard projection symbol represents the front and side view of a truncated cone frustum with standard proportional ratio where base diameter d₂ = D, small diameter d₁ = 0.5D, length L = D, and axial spacing to circle centers = 1.25D (commonly drawn with D = 20mm, d = 10mm, L = 20mm in drawing sheet title blocks). In 1st angle, the side view of the frustum is placed on the opposite side of the viewing direction (circle view to the right of frustum for right-side view); in 3rd angle, the circle view is placed adjacent on the same side as the viewing direction.",
        "added_concepts": ["ISO projection symbol proportions (d=0.5D, L=D)", "Title block projection symbol layout"],
        "bhatt_source": "N.D. Bhatt Chapter 8, Section 8-8 to 8-10, pp. 173-177, FIG. 8-10 and FIG. 8-11",
        "reason": "Specifies exact title block projection symbol proportions."
    },
    "KU-0081": {
        "added_content": " Projection Invariants & Rotating Line Rules: (1) Path of end-points in front view and top view always lie on horizontal locus lines parallel to xy; (2) When a line is rotated to become parallel to VP, its front view shows true length (TL) and true angle θ to HP; (3) When rotated parallel to HP, its top view shows true length (TL) and true angle φ to VP; (4) Alternatively, True Length (TL) and true angles can be found by constructing the coordinate trapezoid on top view and front view lengths.",
        "added_concepts": ["Locus line horizontal invariants", "End-point path parallel to xy", "Trapezoid coordinate alternative"],
        "bhatt_source": "N.D. Bhatt Chapter 10, Section 10-6 to 10-8, pp. 206-212, FIG. 10-15 and FIG. 10-18",
        "reason": "Clarifies projection invariants preventing HP/VP orientation confusion."
    },
    "KU-0094": {
        "added_content": " Traces of Oblique Planes: (1) When a plane is inclined to HP at θ and perpendicular to VP, its Vertical Trace (VT) makes angle θ with xy and its Horizontal Trace (HT) is perpendicular to xy; (2) When inclined to VP at φ and perpendicular to HP, its HT makes angle φ with xy and VT is perpendicular to xy; (3) The two traces of any plane always intersect on the reference line xy.",
        "added_concepts": ["Traces of planes (HT, VT)", "Trace intersection on reference line xy"],
        "bhatt_source": "N.D. Bhatt Chapter 12, Section 12-2 to 12-5, pp. 258-261, Art. 12-3",
        "reason": "Adds explicit trace rules for planes in Module 3."
    },
    "KU-0108": {
        "added_content": " Cutting Plane Angle Criteria: Relative to cone base generator angle β (where generator makes angle β with base): (1) Section plane parallel to base (angle 0° to base / 90° to axis) → Circle; (2) Section plane inclined to base at angle θ < β (or relative to axis, cut angle > semi-apex angle α) cutting all generators → Ellipse; (3) Section plane parallel to generator (angle θ = β to base / cut angle = α to axis) → Parabola; (4) Section plane inclined to base at angle θ > β (or cut angle < α to axis) → Hyperbola; (5) Section plane parallel to axis → Rectangular Hyperbola.",
        "added_concepts": ["Base angle (θ vs β) criteria", "Axial angle (θ_axis vs α) criteria", "Rectangular hyperbola parallel to axis"],
        "bhatt_source": "N.D. Bhatt Chapter 6, Section 6-1 (pp. 101-102) and Chapter 14, Section 14-4 (pp. 331-334, Problems 14-24 to 14-26)",
        "reason": "Provides explicit mathematical angle criteria under both base-angle and axis-angle conventions."
    },
    "KU-0116": {
        "added_content": " Trigonometric Derivation of Isometric Scale: In isometric projection triangle with natural scale on 45° line and isometric scale on 30° line against horizontal reference BO: In △ABO (30° line), BA / BO = 1 / cos 30° = 2 / √3. In △PBO (45° line), BP / BO = 1 / cos 45° = √2 / 1. The ratio of isometric length to true length = BA / BP = (2 / √3) × (1 / √2) = √2 / √3 = √(2/3) ≈ 0.81649 (81.65%, or approx 9/11). Isometric dimensions are reduced by approx 18.35% compared to true dimensions.",
        "added_concepts": ["Trigonometric proof BA/BP = √(2/3)", "cos 45° / cos 30° ratio", "0.81649 reduction factor"],
        "bhatt_source": "N.D. Bhatt Chapter 17, Section 17-2 to 17-3, pp. 418-420, FIG. 17-3",
        "reason": "Adds exact mathematical derivation for isometric scale."
    },
    "KU-0125": {
        "added_content": " Classification of Development Methods: (1) Parallel-line development (for polyhedra with parallel edges: prisms and cylinders, utilizing stretch-out lines); (2) Radial-line development (for single-curved/converging solids: pyramids and cones, using true slant edge as radius); (3) Triangulation development (for transition pieces, hoppers, and non-developable shapes divided into triangles); (4) Approximate method (for double-curved surfaces: spheres, using zone and lune methods). Dedicated procedural construction units are provided in KU-0129 to KU-0132.",
        "added_concepts": ["4-method development taxonomy", "Parallel-line, Radial-line, Triangulation, Approximate methods"],
        "bhatt_source": "N.D. Bhatt Chapter 15, Section 15-1, pp. 352-353",
        "reason": "Restructures surface development overview into comprehensive 4-method taxonomy."
    }
}


def perform_merge():
    # 1. Read existing KUs by file
    enriched_records = {}

    for ku_path in sorted(KNOWLEDGE_DIR.glob("**/knowledge_units.jsonl")):
        if "nd_bhatt" in str(ku_path):
            continue
        lines = ku_path.read_text(encoding="utf-8").splitlines()
        updated_lines = []
        for line in lines:
            if not line.strip():
                continue
            ku_dict = json.loads(line)
            ku_id = ku_dict["id"]
            if ku_id in ENRICHMENT_UPDATES:
                upd = ENRICHMENT_UPDATES[ku_id]
                prev_content = ku_dict["content"]
                ku_dict["content"] = prev_content + upd["added_content"]
                for c in upd["added_concepts"]:
                    if c not in ku_dict.get("key_concepts", []):
                        ku_dict.setdefault("key_concepts", []).append(c)

                enriched_records[ku_id] = {
                    "ku_id": ku_id,
                    "title": ku_dict["title"],
                    "file": str(ku_path.relative_to(KNOWLEDGE_DIR.parent)),
                    "previous_content_summary": prev_content[:200] + "...",
                    "new_content_summary": ku_dict["content"][:250] + "...",
                    "bhatt_source": upd["bhatt_source"],
                    "reason_for_enrichment": upd["reason"]
                }
            updated_lines.append(json.dumps(ku_dict))

        ku_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
        print(f"Updated {ku_path} with enrichments.")

    # 2. Write 13 new Bhatt KUs to data/knowledge/nd_bhatt/knowledge_units.jsonl
    bhatt_dir = KNOWLEDGE_DIR / "nd_bhatt"
    bhatt_dir.mkdir(parents=True, exist_ok=True)
    bhatt_file = bhatt_dir / "knowledge_units.jsonl"

    new_kus = []
    with open(CANDIDATES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cand = json.loads(line)
                # Ensure it conforms to KnowledgeUnit schema
                ku_clean = {
                    "id": cand["id"],
                    "knowledge_type": cand["knowledge_type"],
                    "title": cand["title"],
                    "content": cand["content"],
                    "module_id": cand.get("module_id"),
                    "topic_id": cand.get("topic_id"),
                    "subtopic_id": cand.get("subtopic_id"),
                    "key_concepts": cand.get("key_concepts", []),
                    "procedure_steps": cand.get("procedure_steps", []),
                    "common_mistakes": cand.get("common_mistakes", []),
                    "visual_reference": cand.get("visual_reference"),
                    "source_id": cand["source_id"],
                    "document_id": cand["document_id"],
                    "content_unit_id": cand["content_unit_id"],
                    "page_number": cand["page_number"],
                    "source_url": None
                }
                new_kus.append(ku_clean)

    with open(bhatt_file, "w", encoding="utf-8") as f:
        for ku in new_kus:
            f.write(json.dumps(ku) + "\n")
    print(f"Wrote {len(new_kus)} new KUs to {bhatt_file}")

    # 3. Create Merge Manifest
    manifest = {
        "merge_timestamp": "2026-08-26T21:10:00Z",
        "baseline_ku_count": 128,
        "new_kus_added_count": len(new_kus),
        "enriched_kus_count": len(enriched_records),
        "total_final_ku_count": 128 + len(new_kus),
        "new_kus": [
            {
                "id": k["id"],
                "title": k["title"],
                "module_id": k["module_id"],
                "topic_id": k["topic_id"],
                "source_citation": f"{k['source_id']} ({k['content_unit_id']}) p.{k['page_number']}"
            } for k in new_kus
        ],
        "enriched_kus": list(enriched_records.values())
    }

    with open(MERGE_MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Created merge manifest at {MERGE_MANIFEST_FILE}")


if __name__ == "__main__":
    perform_merge()
