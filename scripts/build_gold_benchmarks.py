"""Generates audited gold benchmark, Bhatt supplemental benchmark, and 98-question master benchmark."""

import json
from pathlib import Path

EVAL_DIR = Path("data/evaluation")
ORIGINAL_85_FILE = EVAL_DIR / "gold_questions.jsonl"
AUDIT_REPORT_FILE = EVAL_DIR / "gold_ground_truth_audit.json"
BHATT_13_FILE = EVAL_DIR / "bhatt_gold_questions.jsonl"
MASTER_98_FILE = EVAL_DIR / "gold_questions_98.jsonl"

# 13 Dedicated N.D. Bhatt Benchmark Questions
BHATT_13_QUESTIONS = [
    {
        "question_id": "GOLD-086",
        "question": "What is the procedure to draw the lateral surface development of a truncated right prism using the parallel-line method?",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M5",
        "topic_id": "M5-T02",
        "expected_knowledge_unit_ids": ["KU-0129"],
        "reference_answer": "Draw the orthographic front and top views of the prism. In line with the base, draw a horizontal stretch-out baseline equal to the base perimeter P = n * s. Divide into n equal parts, erect vertical edge lines equal to true height H, project cut points horizontally from front view onto corresponding vertical generators, and connect them with straight lines.",
        "evaluation_notes": "Verify mention of baseline equal to base perimeter n*s, vertical stretch-out generators, horizontal projection of cut points from front view, and straight line connections."
    },
    {
        "question_id": "GOLD-087",
        "question": "How is the lateral surface of a truncated cylinder developed using parallel stretch-out lines and circular generator divisions?",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M5",
        "topic_id": "M5-T02",
        "expected_knowledge_unit_ids": ["KU-0130"],
        "reference_answer": "Divide the circular top view into 12 equal divisions and project vertical generators onto the front view. Draw a horizontal stretch-out baseline equal to circumference L = pi * D. Erect vertical generators at 12 equal intervals, project cut points horizontally from the front view onto the corresponding generators, and draw a smooth continuous curve through the points.",
        "evaluation_notes": "Must mention stretch-out length pi*D, dividing into 12 generators, horizontal projector transfer, and connecting with a smooth curve."
    },
    {
        "question_id": "GOLD-088",
        "question": "State the formula for the development sector angle of a right circular cone and describe the radial-line development procedure.",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M5",
        "topic_id": "M5-T02",
        "expected_knowledge_unit_ids": ["KU-0131"],
        "reference_answer": "The development sector angle is theta = (R / L) * 360 degrees, where R is base radius and L is true slant generator length. Strike an arc of radius L subtending angle theta. Divide into 12 radial generators. For a truncated cone, project cut points horizontally onto the extreme contour generator in front view, transfer true slant lengths radially from apex O to each generator, and join with a smooth curve.",
        "evaluation_notes": "Must state theta = (R/L)*360, radial arc of radius L, projecting to extreme true length generator, and radial transfer from apex."
    },
    {
        "question_id": "GOLD-089",
        "question": "How do you find the true length of a pyramid slant edge to draw its lateral surface development by the radial-line method?",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M5",
        "topic_id": "M5-T02",
        "expected_knowledge_unit_ids": ["KU-0132"],
        "reference_answer": "Determine the true length (TL) of the slant edge by rotating it parallel to the xy line in the top view and projecting to the front view. With apex O as center and radius equal to true length, draw an arc. Step off the base chord lengths s consecutively n times and connect base corners with straight chords. Transfer cut points from true length edge radially from O.",
        "evaluation_notes": "Must include finding slant edge true length by rotation, striking development arc with true slant length, marking straight base chords, and straight cut lines."
    },
    {
        "question_id": "GOLD-090",
        "question": "Define the involute of a circle and explain how to construct a normal and tangent to the curve at any given point.",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M1",
        "topic_id": "M1-T06",
        "expected_knowledge_unit_ids": ["KU-0133", "KU-0065"],
        "reference_answer": "An involute of a circle is the locus traced by the end of a taut string unwinding from the circle circumference. To construct normal and tangent at point N: Join N to circle center C. Draw a semicircle on diameter CN to cut the circle at tangent point M. The line NM is the normal to the involute, and the perpendicular line to NM passing through N is the tangent.",
        "evaluation_notes": "Check for taut string unwinding definition, semicircle on CN to locate tangent point M on circle, line NM as normal, and perpendicular as tangent."
    },
    {
        "question_id": "GOLD-091",
        "question": "Describe the step-by-step construction of the involute of a regular polygon using successive vertex arc centers.",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M1",
        "topic_id": "M1-T06",
        "expected_knowledge_unit_ids": ["KU-0134"],
        "reference_answer": "Draw the regular polygon of side s. Extend all sides in sequence in the direction of unwinding. Starting at one vertex, draw successive circular arcs using the polygon vertices as centers in sequence. The radius increases by side length s at each step (r1 = s, r2 = 2s, r3 = 3s... rn = n*s), ending at total perimeter length n*s.",
        "evaluation_notes": "Must mention extending polygon sides sequentially, successive vertex centers, and radius increments equal to side length s ending at total perimeter n*s."
    },
    {
        "question_id": "GOLD-092",
        "question": "What is the difference between an epicycloid and a hypocycloid, and how is the subtended angle of the directing arc calculated?",
        "question_type": "conceptual",
        "difficulty": "medium",
        "module_id": "M1",
        "topic_id": "M1-T07",
        "expected_knowledge_unit_ids": ["KU-0135"],
        "reference_answer": "An epicycloid is generated by a point on a circle rolling on the outside of a directing circle, while a hypocycloid is generated by rolling on the inside of a directing circle. The angle subtended by one complete revolution at the directing circle center is theta = (r / R) * 360 degrees, where r is rolling radius and R is directing radius. The center locus radius is R + r for epicycloid and R - r for hypocycloid.",
        "evaluation_notes": "Must distinguish external rolling (epicycloid) vs internal rolling (hypocycloid), state theta = (r/R)*360, and center locus radius (R+r vs R-r)."
    },
    {
        "question_id": "GOLD-093",
        "question": "Define a cylindrical helix and explain how its pitch and helix angle are determined on a developed surface.",
        "question_type": "conceptual",
        "difficulty": "medium",
        "module_id": "M1",
        "topic_id": "M1-T08",
        "expected_knowledge_unit_ids": ["KU-0136"],
        "reference_answer": "A cylindrical helix is a curve generated by a point moving uniformly along the axial surface of a cylinder while simultaneously rotating uniformly around the axis. The pitch (P) is the axial distance advanced in one complete revolution (360 degrees). When developed, the helix becomes the straight hypotenuse of a right triangle with base equal to circumference pi*D and height equal to pitch P, with helix angle tan alpha = P / (pi*D).",
        "evaluation_notes": "Check for uniform axial and rotational motion, pitch definition as axial advance per revolution, development as straight hypotenuse of pi*D by P rectangle, and tan alpha = P/(pi*D)."
    },
    {
        "question_id": "GOLD-094",
        "question": "How is the trapezoid method used to determine the true length and true inclinations of an oblique straight line?",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M2",
        "topic_id": "M2-T03",
        "expected_knowledge_unit_ids": ["KU-0137", "KU-0085"],
        "reference_answer": "The trapezoid method constructs the true geometric trapezoid formed by the line projection and perpendicular coordinate distances. For true length and true angle to HP (theta): on top view length ab, erect perpendiculars equal to vertical heights of a' and b' above xy (distances from HP); the hypotenuse A0B0 gives True Length and inclination theta. For true angle to VP (phi): on front view a'b', erect perpendiculars equal to distances of a and b below xy (distances from VP); hypotenuse A1B1 gives True Length and inclination phi.",
        "evaluation_notes": "Must explain erecting HP heights on top view baseline for theta and VP distances on front view baseline for phi, with hypotenuse giving True Length."
    },
    {
        "question_id": "GOLD-095",
        "question": "Explain the double auxiliary plane method for determining the edge view and true shape of an oblique plane lamina.",
        "question_type": "procedural",
        "difficulty": "hard",
        "module_id": "M3",
        "topic_id": "M3-T02",
        "expected_knowledge_unit_ids": ["KU-0138"],
        "reference_answer": "1. Construct a true-length horizontal line on the plane in top view. 2. Set first auxiliary reference line X1Y1 perpendicular to the true-length line; projecting vertices gives the edge-view (line view) and true inclination to HP (theta). 3. Set second auxiliary reference line X2Y2 parallel to the edge-view line; projecting vertices perpendicular to X2Y2 gives the True Shape of the plane lamina.",
        "evaluation_notes": "Check for X1Y1 perpendicular to true-length line for edge view/angle theta, and X2Y2 parallel to edge view for True Shape."
    },
    {
        "question_id": "GOLD-096",
        "question": "When a pyramid or cone is freely suspended from a base corner, where is its Center of Gravity located and how are its projections drawn?",
        "question_type": "procedural",
        "difficulty": "hard",
        "module_id": "M4",
        "topic_id": "M4-T06",
        "expected_knowledge_unit_ids": ["KU-0139"],
        "reference_answer": "When freely suspended, the line joining the suspension point to the Center of Gravity (CG) must hang vertically (perpendicular to HP / perpendicular to xy in front view). For a pyramid or cone, CG lies on the central axis at h/4 from the base. In top view, orient the suspension line parallel to xy, mark CG (G) at h/4 on the axis in front view, join suspension corner A to G, and tilt the front view so that A'G' is vertical.",
        "evaluation_notes": "Must state line joining suspension point to CG hangs vertical, CG location is h/4 from base on axis, and tilting front view so suspension line is vertical."
    },
    {
        "question_id": "GOLD-097",
        "question": "How is the cutting-plane method applied to find the line of intersection between two interpenetrating cylinders?",
        "question_type": "procedural",
        "difficulty": "hard",
        "module_id": "M5",
        "topic_id": "M5-T05",
        "expected_knowledge_unit_ids": ["KU-0140"],
        "reference_answer": "Draw the orthographic views of the intersecting cylinders. Pass a series of parallel horizontal (or vertical) cutting planes through critical generators and extreme profile points. In each cutting plane, determine the cut outlines (straight line generators on one cylinder, circular/rectangular sections on the other). Mark their crossing intersection points, project onto front and top views, and connect with a smooth curve.",
        "evaluation_notes": "Must mention passing cutting planes through critical generators, determining cut outlines, finding intersection points on each plane, and connecting into a smooth curve."
    },
    {
        "question_id": "GOLD-098",
        "question": "Describe the systematic procedure for identifying missing lines and constructing a missing third orthographic view from two given views.",
        "question_type": "procedural",
        "difficulty": "medium",
        "module_id": "M5",
        "topic_id": "M5-T03",
        "expected_knowledge_unit_ids": ["KU-0141"],
        "reference_answer": "Align the two given views (front and top) within their bounding box. Correlate visible features using vertical projectors and classify surfaces into normal, inclined, and oblique. Check for unrepresented level changes (steps, recesses) and add missing visible or hidden dashed lines. To construct the missing side view, project heights horizontally from the front view and transfer depths from the top view using a 45-degree mitre line, delineating hidden edges with dashed lines.",
        "evaluation_notes": "Must describe vertical projector correlation across views, checking for surface steps/recesses, 45-degree mitre line depth transfer, and dashed hidden lines."
    }
]


def generate_all_benchmarks():
    # 1. Read existing 85 questions and apply target audit corrections
    original_records = []
    audit_log = []

    with open(ORIGINAL_85_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                original_records.append(json.loads(line))

    for rec in original_records:
        qid = rec["question_id"]
        prev_ids = list(rec["expected_knowledge_unit_ids"])

        if qid == "GOLD-042":
            rec["expected_knowledge_unit_ids"] = ["KU-0065", "KU-0133"]
            audit_log.append({
                "question_id": qid,
                "question": rec["question"],
                "previous_expected_ids": prev_ids,
                "new_expected_ids": ["KU-0065", "KU-0133"],
                "reason": "KU-0133 is the source-grounded procedural construction of the involute of a circle from N.D. Bhatt, matching KU-0065 topic-for-topic.",
                "evidence": "Both KU-0065 and KU-0133 describe constructing the circle involute via 12-part division and unwound circumference tangents.",
                "decision": "EQUIVALENT_ACCEPTED"
            })
        elif qid == "GOLD-057":
            rec["expected_knowledge_unit_ids"] = ["KU-0085", "KU-0137"]
            audit_log.append({
                "question_id": qid,
                "question": rec["question"],
                "previous_expected_ids": prev_ids,
                "new_expected_ids": ["KU-0085", "KU-0137"],
                "reason": "KU-0137 is the detailed procedural trapezoid method for true length from N.D. Bhatt, exactly fulfilling the question target.",
                "evidence": "Both KU-0085 and KU-0137 describe constructing coordinate trapezoids on top and front view baselines to obtain true length.",
                "decision": "EQUIVALENT_ACCEPTED"
            })

    # Save audited 85 questions (overwriting in place)
    with open(ORIGINAL_85_FILE, "w", encoding="utf-8") as f:
        for rec in original_records:
            f.write(json.dumps(rec) + "\n")

    # Save audit report
    with open(AUDIT_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "total_questions_audited": len(original_records),
            "corrections_applied_count": len(audit_log),
            "corrections": audit_log
        }, f, indent=2)

    # Save 13 Bhatt questions
    with open(BHATT_13_FILE, "w", encoding="utf-8") as f:
        for bq in BHATT_13_QUESTIONS:
            f.write(json.dumps(bq) + "\n")

    # Save 98 master questions (85 + 13)
    master_98 = original_records + BHATT_13_QUESTIONS
    with open(MASTER_98_FILE, "w", encoding="utf-8") as f:
        for mq in master_98:
            f.write(json.dumps(mq) + "\n")

    print(f"Generated benchmarks:")
    print(f"  - Audited 85 questions: {ORIGINAL_85_FILE} (2 corrections applied)")
    print(f"  - 13 Bhatt questions: {BHATT_13_FILE}")
    print(f"  - 98 Master benchmark: {MASTER_98_FILE}")


if __name__ == "__main__":
    generate_all_benchmarks()
