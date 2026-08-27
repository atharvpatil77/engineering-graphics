"""Audit all 85 gold questions against the 141-KU production corpus."""

import json
from pathlib import Path
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever
from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeUnit

GOLD_FILE = Path("data/evaluation/gold_questions.jsonl")
KNOWLEDGE_DIR = Path("data/knowledge")

# Load all 141 KUs for quick lookup
all_kus = {}
for p in KNOWLEDGE_DIR.rglob("*.jsonl"):
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ku = json.loads(line)
            all_kus[ku["id"]] = ku

retriever = KnowledgeRetriever()

questions = []
with open(GOLD_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            questions.append(json.loads(line))

audit_records = []
for q in questions:
    qid = q["question_id"]
    qtext = q["question"]
    expected_ids = q.get("expected_knowledge_unit_ids", [])

    # Retrieve top 5 from 141-KU corpus
    results = retriever.search(qtext, limit=5)
    retrieved_ids = [r.id for r in results]

    # Check if any new Bhatt KUs (KU-0129 to KU-0141) are retrieved
    bhatt_in_top5 = [r.id for r in results if int(r.id.split("-")[1]) >= 129]

    audit_records.append({
        "question_id": qid,
        "question": qtext,
        "expected_ids": expected_ids,
        "expected_titles": [all_kus.get(eid, {}).get("title", "Unknown") for eid in expected_ids],
        "top5_retrieved": [f"{r.id}: {r.title}" for r in results],
        "bhatt_in_top5": bhatt_in_top5,
        "hit_top1": retrieved_ids[0] in expected_ids if retrieved_ids else False,
        "rank": next((i for i, r in enumerate(retrieved_ids, 1) if r in expected_ids), None)
    })

# Dump full audit for analysis
with open("data/evaluation/raw_gold_audit_scan.json", "w", encoding="utf-8") as f:
    json.dump(audit_records, f, indent=2)

print(f"Scanned {len(questions)} questions. Written to data/evaluation/raw_gold_audit_scan.json")
