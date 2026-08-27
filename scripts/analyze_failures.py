"""Analyze exact failures and regressions on 85-question gold benchmark."""

import json

with open("data/evaluation/nd_bhatt_retrieval_eval_comparison.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("=== DENSE TOP-1 FAILURES (Expanded 141-KU) ===")
for fail in data["failures_analysis_dense"]:
    print(f"\nQuestion ID: {fail['id']}")
    print(f"  Q: {fail['question']}")
    print(f"  Expected: {fail['expected_ids']}")
    print(f"  Retrieved Rank: {fail['rank']}")
    print(f"  Top-1 Retrieved: {fail['retrieved_ids'][0] if fail['retrieved_ids'] else 'None'}")
    print(f"  Top-5 Retrieved: {fail['retrieved_ids']}")

print("\n=== RERANK TOP-1 FAILURES (Expanded 141-KU) ===")
for fail in data["failures_analysis_rerank"]:
    print(f"\nQuestion ID: {fail['id']}")
    print(f"  Q: {fail['question']}")
    print(f"  Expected: {fail['expected_ids']}")
    print(f"  Retrieved Rank: {fail['rank']}")
    print(f"  Top-1 Retrieved: {fail['retrieved_ids'][0] if fail['retrieved_ids'] else 'None'}")
    print(f"  Top-5 Retrieved: {fail['retrieved_ids']}")
