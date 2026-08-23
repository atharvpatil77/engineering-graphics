import pytest
from pydantic import ValidationError

from engineering_graphics_ai.dataset.knowledge_schema import (
    KnowledgeType,
    KnowledgeUnit,
)


def make_valid_unit() -> KnowledgeUnit:
    return KnowledgeUnit(
        id="KU-0001",
        knowledge_type=KnowledgeType.DEFINITION,
        title="Definition of a solid",
        content="A solid is a three-dimensional object bounded by surfaces.",
        module_id="M4",
        topic_id="M4-T01",
        key_concepts=["solid", "three-dimensional object"],
        source_id="S3-B",
        document_id="s3-b-lecture10-projection-of-solids",
        content_unit_id="s3-b-lecture10-projection-of-solids:page:002",
        page_number=2,
        source_url=(
            "https://www.iitg.ac.in/rkbc/ME111/"
            "Lecture10%20Projection%20of%20solids.pdf"
        ),
    )


def test_valid_knowledge_unit():
    unit = make_valid_unit()

    assert unit.id == "KU-0001"
    assert unit.module_id == "M4"
    assert unit.topic_id == "M4-T01"


@pytest.mark.parametrize(
    "invalid_id",
    ["KU-001", "KU-00001", "EG-001", "KU-ABC1"],
)
def test_invalid_knowledge_id(invalid_id):
    with pytest.raises(ValidationError):
        KnowledgeUnit(
            **{
                **make_valid_unit().model_dump(),
                "id": invalid_id,
            }
        )


def test_unknown_topic_is_rejected():
    with pytest.raises(ValidationError):
        KnowledgeUnit(
            **{
                **make_valid_unit().model_dump(),
                "topic_id": "M4-T99",
            }
        )


def test_subtopic_must_belong_to_topic():
    with pytest.raises(ValidationError):
        KnowledgeUnit(
            **{
                **make_valid_unit().model_dump(),
                "topic_id": "M4-T01",
                "subtopic_id": "M4-T05-S01",
            }
        )


def test_procedure_can_have_steps():
    unit = KnowledgeUnit(
        **{
            **make_valid_unit().model_dump(),
            "knowledge_type": KnowledgeType.PROCEDURE,
            "title": "Projection procedure",
            "procedure_steps": [
                "Draw the initial reference view.",
                "Project the required points.",
                "Complete the final view.",
            ],
        }
    )

    assert len(unit.procedure_steps) == 3
    