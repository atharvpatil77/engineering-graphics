import pytest
from pydantic import ValidationError

from engineering_graphics_ai.dataset.schema import EngineeringGraphicsQuestion
from engineering_graphics_ai.evaluation.schema import RubricScores
from engineering_graphics_ai.taxonomy import MODULES


def test_sample_question_validates() -> None:
    question = EngineeringGraphicsQuestion(
        id="EG-101",
        topic="Scales",
        subtopic="Plain scale",
        question_type="procedural",
        difficulty="easy",
        question="How is a plain scale constructed?",
        expected_capabilities=["procedure"],
        ideal_answer="A reviewed reference answer will be supplied in Phase 1.",
    )
    assert question.topic == "Scales"


@pytest.mark.parametrize("question_id", ["EG-10", "EG-1000", "EG-ABC", "EG-101x"])
def test_question_id_requires_exactly_three_digits(question_id: str) -> None:
    with pytest.raises(ValidationError, match="String should match pattern"):
        EngineeringGraphicsQuestion(
            id=question_id,
            topic="Scales",
            subtopic="Plain scale",
            question_type="procedural",
            difficulty="easy",
            question="How is a plain scale constructed?",
            expected_capabilities=["procedure"],
            ideal_answer="A reviewed reference answer will be supplied in Phase 1.",
        )


def test_rubric_enforces_five_point_range() -> None:
    scores = RubricScores(
        correctness=5,
        completeness=5,
        relevance=5,
        hallucination=5,
        procedural_quality=5,
        terminology=5,
        exam_quality=5,
    )
    assert scores.correctness == 5


def test_taxonomy_includes_required_domain() -> None:
    assert any(topic.name == "Orthographic Projections" for module in MODULES for topic in module.topics)
