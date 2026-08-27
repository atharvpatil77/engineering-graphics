"""Check all 85 questions for potential equivalent targets in the expanded 141-KU corpus."""

import json
from pathlib import Path

GOLD_FILE = Path("data/evaluation/gold_questions.jsonl")
KNOWLEDGE_DIR = Path("data/knowledge")

all_kus = {}
for p in KNOWLEDGE_DIR.rglob("*.jsonl"):
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ku = json.loads(line)
            all_kus[ku["id"]] = ku

with open(GOLD_FILE, "r", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f if line.strip()]

# Compare question topics with Bhatt KUs
bhatt_kus = {k: v for k, v in all_kus.items() if int(k.split("-")[1]) >= 129}

print("=== CANDIDATE EQUIVALENCE ANALYSIS ===")
for q in questions:
    qid = q["question_id"]
    qtext = q["question"]
    expected_ids = q.get("expected_knowledge_unit_ids", [])

    for b_id, b_ku in bhatt_kus.items():
        # Check topic overlap
        for eid in expected_ids:
            e_ku = all_kus.get(eid, {})
            # Look for strong title similarity or identical core topic
            e_title = e_ku.get("title", "").lower()
            b_title = b_ku.get("title", "").lower()

            # Check if both have "involute of a circle"
            if "involute of a circle" in e_title and "involute of a circle" in b_title:
                print(f"MATCH: {qid} | Expected: {eid} ({e_ku.get('title')}) <--> Bhatt: {b_id} ({b_ku.get('title')})")
            # Check if both have "trapezoid method"
            elif "trapezoid method" in e_title and "trapezoid method" in b_title:
                print(f"MATCH: {qid} | Expected: {eid} ({e_ku.get('title')}) <--> Bhatt: {b_id} ({b_ku.get('title')})")
            # Check other topics
            elif "development" in e_title and "development" in b_title and any(w in e_title and w in b_title for w in ["prism", "cylinder", "cone", "pyramid"]):
                print(f"DEV MATCH: {qid} | Expected: {eid} ({e_ku.get('title')}) <--> Bhatt: {b_id} ({b_ku.get('title')})")
            elif "epicycloid" in e_title and "epicycloid" in b_title:
                print(f"CYCLOID MATCH: {qid} | Expected: {eid} ({e_ku.get('title')}) <--> Bhatt: {b_id} ({b_ku.get('title')})")
            elif "helix" in e_title and "helix" in b_title:
                print(f"HELIX MATCH: {qid} | Expected: {eid} ({e_ku.get('title')}) <--> Bhatt: {b_id} ({b_ku.get('title')})")
            elif "suspended" in e_title and "suspended" in b_title:
                print(f"SUSPENDED MATCH: {qid} | Expected: {eid} ({e_ku.get('title')}) <--> Bhatt: {b_id} ({b_ku.get('title')})")
            elif "missing view" in e_title and "missing view" in b_title:
                print(f"VIEW MATCH: {qid} | Expected: {eid} ({e_ku.get('title')}) <--> Bhatt: {b_id} ({b_ku.get('title')})")
