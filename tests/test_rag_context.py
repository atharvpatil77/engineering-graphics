from engineering_graphics_ai.rag.context import build_context
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


def make_result(**overrides) -> RetrievedChunk:
    values = {
        "id": "KU-0006",
        "knowledge_type": "procedure",
        "title": "Dividing a Line into Equal Parts",
        "content": "Divide a line using an auxiliary line and parallel construction lines.",
        "module_id": "M1",
        "topic_id": "M1-T01",
        "subtopic_id": None,
        "key_concepts": ["equal division", "parallel lines"],
        "procedure_steps": ["Draw an auxiliary line.", "Draw parallel lines through the marked points."],
        "common_mistakes": ["Using unequal auxiliary divisions."],
        "visual_reference": None,
        "source_id": "S3-B",
        "document_id": "s3-b-lecture2-geometrical-construction",
        "content_unit_id": "s3-b-lecture2-geometrical-construction:page:013",
        "page_number": 13,
        "source_url": "https://www.iitg.ac.in/rkbc/me111.htm",
        "score": 0.734,
    }
    values.update(overrides)
    return RetrievedChunk.model_validate(values)


def test_context_contains_retrieved_metadata():
    results = [make_result()]

    context = build_context(results)

    assert "KU-0006" in context
    assert "Dividing a Line into Equal Parts" in context
    assert "Type: procedure" in context
    assert "M1-T01" in context
    assert "Page: 13" in context
    assert "Divide a line using an auxiliary line" in context
    assert "Procedure:" in context
    assert "1. Draw an auxiliary line." in context
    assert "Common mistakes:" in context


def test_empty_results_return_safe_message():
    context = build_context([])

    assert context == (
        "No relevant Engineering Graphics knowledge was retrieved."
    )


def test_multiple_results_are_preserved():
    results = [
        make_result(),
        make_result(
            id="KU-0005",
            title="Bisecting a Line",
            content="Locate the midpoint using a geometric construction.",
            content_unit_id="s3-b-lecture2-geometrical-construction:page:012",
            page_number=12,
        ),
    ]

    context = build_context(results)

    assert "[Knowledge 1]" in context
    assert "[Knowledge 2]" in context
    assert "KU-0006" in context
    assert "KU-0005" in context
