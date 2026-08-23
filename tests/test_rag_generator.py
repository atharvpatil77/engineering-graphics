import pytest

from engineering_graphics_ai.rag.generator import FakeLLMProvider, RAGGenerationError, RAGGenerator
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


def chunk() -> RetrievedChunk:
    return RetrievedChunk.model_validate({
        "id": "KU-0006", "knowledge_type": "procedure", "title": "Dividing a Line into Equal Parts",
        "content": "Use an auxiliary line and parallel construction lines.", "module_id": "M1", "topic_id": "M1-T01",
        "subtopic_id": None, "key_concepts": ["equal division"], "procedure_steps": ["Draw an auxiliary line."],
        "common_mistakes": [], "visual_reference": None, "source_id": "S3-B",
        "document_id": "s3-b-lecture2-geometrical-construction", "content_unit_id": "s3-b-lecture2-geometrical-construction:page:013",
        "page_number": 13, "source_url": "https://www.iitg.ac.in/rkbc/me111.htm", "score": 0.8,
    })


class StubRetriever:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, limit: int = 5) -> list[RetrievedChunk]:
        self.calls.append((query, limit))
        return self.results


def test_generator_orchestrates_retrieval_context_prompt_and_provider() -> None:
    retriever = StubRetriever([chunk()])
    provider = FakeLLMProvider("A grounded answer.")
    result = RAGGenerator(retriever, provider).generate("How do I divide a line?", limit=3)

    assert result.answer == "A grounded answer."
    assert retriever.calls == [("How do I divide a line?", 3)]
    assert result.retrieved_chunks[0].id == "KU-0006"
    assert "Use an auxiliary line" in result.context
    assert provider.prompts and "How do I divide a line?" in provider.prompts[0]


def test_generator_handles_empty_retrieval_safely() -> None:
    provider = FakeLLMProvider("Knowledge is insufficient.")
    result = RAGGenerator(StubRetriever([]), provider).generate("Explain a helix.")

    assert result.retrieved_chunks == []
    assert "No relevant Engineering Graphics knowledge" in result.context
    assert "Knowledge is insufficient." == result.answer


def test_generator_wraps_provider_failures() -> None:
    generator = RAGGenerator(StubRetriever([chunk()]), FakeLLMProvider(error=ConnectionError("offline")))

    with pytest.raises(RAGGenerationError, match="provider generation failed"):
        generator.generate("How do I divide a line?")
