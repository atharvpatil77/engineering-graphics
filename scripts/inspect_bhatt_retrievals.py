"""Analyze questions where Bhatt KUs appeared in top retrieval results."""

import json

with open("data/evaluation/raw_gold_audit_scan.json", "r", encoding="utf-8") as f:
    scans = json.load(f)

print("=== QUESTIONS RETRIEVING BHATT KUS IN TOP 5 ===")
bhatt_questions = [s for s in scans if s["bhatt_in_top5"]]
print(f"Total: {len(bhatt_questions)} questions\n")

for item in bhatt_questions:
    print(f"Question ID: {item['question_id']}")
    print(f"  Question: {item['question']}")
    print(f"  Expected IDs: {item['expected_ids']} -> {item['expected_titles']}")
    print(f"  Top 5 Retrieved: {item['top5_retrieved']}")
    print(f"  Bhatt in Top 5: {item['bhatt_in_top5']}")
    print(f"  Current Rank: {item['rank']}")
    print("-" * 50)
