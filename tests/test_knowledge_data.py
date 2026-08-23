import json
from pathlib import Path

from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeUnit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_ROOT = PROJECT_ROOT / "data" / "knowledge"


def load_knowledge_units() -> list[KnowledgeUnit]:
    units = []

    for path in sorted(KNOWLEDGE_ROOT.rglob("*.jsonl")):
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AssertionError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc

            try:
                units.append(KnowledgeUnit.model_validate(record))
            except Exception as exc:
                raise AssertionError(
                    f"Invalid KnowledgeUnit in {path} at line {line_number}: {exc}"
                ) from exc

    return units


def test_knowledge_dataset_exists():
    assert KNOWLEDGE_ROOT.exists()
    assert any(KNOWLEDGE_ROOT.rglob("*.jsonl"))


def test_all_knowledge_records_validate():
    units = load_knowledge_units()

    assert len(units) >= 1


def test_knowledge_ids_are_unique():
    units = load_knowledge_units()

    ids = [unit.id for unit in units]

    assert len(ids) == len(set(ids))


def test_knowledge_units_have_source_provenance():
    units = load_knowledge_units()

    for unit in units:
        assert unit.source_id
        assert unit.document_id
        assert unit.content_unit_id
        assert unit.page_number >= 1


def test_knowledge_units_have_curriculum_mapping():
    units = load_knowledge_units()

    for unit in units:
        assert unit.module_id is not None
        assert unit.topic_id is not None