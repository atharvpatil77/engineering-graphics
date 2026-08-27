"""Validates the expanded 141-KU production corpus."""

import json
from pathlib import Path
from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeType, KnowledgeUnit
from engineering_graphics_ai.taxonomy import get_module, get_subtopic, get_topic

KNOWLEDGE_DIR = Path("data/knowledge")
EVAL_DIR = Path("data/evaluation")
VALIDATION_REPORT_FILE = EVAL_DIR / "corpus_validation_report.json"

def validate_corpus():
    kus: list[KnowledgeUnit] = []
    errors = []
    ids_seen = set()
    titles_seen = set()
    files_checked = []

    for path in sorted(KNOWLEDGE_DIR.rglob("*.jsonl")):
        files_checked.append(str(path))
        lines = path.read_text(encoding="utf-8").splitlines()
        for lno, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                ku = KnowledgeUnit.model_validate(data)

                # Check uniqueness
                if ku.id in ids_seen:
                    errors.append(f"Duplicate ID {ku.id} in {path}:{lno}")
                ids_seen.add(ku.id)

                if ku.title in titles_seen:
                    errors.append(f"Duplicate title '{ku.title}' in {path}:{lno}")
                titles_seen.add(ku.title)

                # Validate taxonomy
                if ku.module_id and not get_module(ku.module_id):
                    errors.append(f"Invalid module_id '{ku.module_id}' in {ku.id}")
                if ku.topic_id and not get_topic(ku.topic_id):
                    errors.append(f"Invalid topic_id '{ku.topic_id}' in {ku.id}")
                if ku.subtopic_id and not get_subtopic(ku.subtopic_id):
                    errors.append(f"Invalid subtopic_id '{ku.subtopic_id}' in {ku.id}")

                if "nd_bhatt" in str(path) and ku.knowledge_type == KnowledgeType.PROCEDURE and len(ku.procedure_steps) == 0:
                    errors.append(f"New procedural KU {ku.id} has no procedure_steps")

                kus.append(ku)
            except Exception as exc:
                errors.append(f"Validation error in {path}:{lno} - {exc}")

    # Module distribution
    module_dist = {}
    type_dist = {}
    source_dist = {}
    for ku in kus:
        m = ku.module_id or "Unassigned"
        module_dist[m] = module_dist.get(m, 0) + 1
        t = ku.knowledge_type.value
        type_dist[t] = type_dist.get(t, 0) + 1
        s = ku.source_id
        source_dist[s] = source_dist.get(s, 0) + 1

    report = {
        "validation_passed": len(errors) == 0 and len(kus) == 141,
        "total_knowledge_units": len(kus),
        "expected_count": 141,
        "files_checked_count": len(files_checked),
        "files_checked": files_checked,
        "error_count": len(errors),
        "errors": errors,
        "distribution_by_module": module_dist,
        "distribution_by_type": type_dist,
        "distribution_by_source": source_dist
    }

    with open(VALIDATION_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Corpus Validation Report: {len(kus)} KUs validated across {len(files_checked)} files.")
    print(f"Status: {'PASSED' if report['validation_passed'] else 'FAILED'}. Errors: {len(errors)}")
    print(f"Module Breakdown: {module_dist}")
    print(f"Source Breakdown: {source_dist}")

if __name__ == "__main__":
    validate_corpus()
