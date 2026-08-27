"""Read and display the source dump sections for detailed verification."""

import json

with open("data/processed/nd_bhatt_audit/verification_source_dumps.json", "r", encoding="utf-8") as f:
    dumps = json.load(f)

for key, text in dumps.items():
    print(f"\n{'='*30} {key.upper()} {'='*30}")
    lines = [l for l in text.splitlines() if l.strip()]
    for line in lines[:35]:
        print(line)
