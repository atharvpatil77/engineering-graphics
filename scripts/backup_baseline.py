"""Create complete safety backup of baseline 128-KU corpus and embeddings."""

import json
import shutil
from pathlib import Path

BACKUP_DIR = Path("data/backup_baseline_128ku")
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

# 1. Backup data/knowledge
if (BACKUP_DIR / "knowledge").exists():
    shutil.rmtree(BACKUP_DIR / "knowledge")
shutil.copytree("data/knowledge", BACKUP_DIR / "knowledge")

# 2. Backup data/embeddings
if (BACKUP_DIR / "embeddings").exists():
    shutil.rmtree(BACKUP_DIR / "embeddings")
shutil.copytree("data/embeddings", BACKUP_DIR / "embeddings")

# 3. Backup gold questions
shutil.copy("data/evaluation/gold_questions.jsonl", BACKUP_DIR / "gold_questions.jsonl")

# 4. Record baseline metadata
baseline_meta = {
    "baseline_git_commit": "198bc96",
    "baseline_description": "Release Engineering Graphics AI core",
    "knowledge_units_count": 128,
    "embeddings_count": 128,
    "embedding_dimensions": 384,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "gold_benchmark_questions": 85,
    "baseline_metrics_85_questions": {
        "dense": {
            "recall@1": 0.88235,
            "recall@3": 0.97647,
            "recall@5": 1.00000,
            "mrr": 0.93222
        },
        "dense_plus_reranker": {
            "recall@1": 0.88235,
            "recall@3": 0.97647,
            "recall@5": 1.00000,
            "mrr": 0.93222
        },
        "hybrid": {
            "recall@1": 0.88235,
            "recall@3": 0.97647,
            "recall@5": 1.00000,
            "mrr": 0.93222
        }
    }
}

with open(BACKUP_DIR / "baseline_manifest.json", "w", encoding="utf-8") as f:
    json.dump(baseline_meta, f, indent=2)

print(f"Safety snapshot created at {BACKUP_DIR}")
