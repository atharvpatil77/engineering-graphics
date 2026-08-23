import json

import numpy as np

from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever


class FakeEmbedder:
    def embed_text(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Cannot embed empty text.")
        return [1.0, 0.0]


def make_retriever(tmp_path) -> KnowledgeRetriever:
    metadata = [{
        "id": "KU-9998",
        "knowledge_type": "procedure",
        "title": "Dividing a Line into Equal Parts",
        "content": "Use an auxiliary line and parallel construction lines.",
        "module_id": "M1",
        "topic_id": "M1-T01",
        "subtopic_id": None,
        "key_concepts": ["equal division", "parallel lines"],
        "procedure_steps": ["Draw an auxiliary line.", "Draw parallel construction lines."],
        "common_mistakes": ["Using unequal divisions."],
        "visual_reference": None,
        "source_id": "S3-B",
        "document_id": "s3-b-lecture2-geometrical-construction",
        "content_unit_id": "s3-b-lecture2-geometrical-construction:page:013",
        "page_number": 13,
        "source_url": "https://www.iitg.ac.in/rkbc/me111.htm",
    }]
    embeddings_path = tmp_path / "embeddings.npy"
    metadata_path = tmp_path / "metadata.json"
    np.save(embeddings_path, np.asarray([[1.0, 0.0]], dtype=np.float32))
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return KnowledgeRetriever(embeddings_path, metadata_path, embedder=FakeEmbedder())


def test_retriever_returns_typed_complete_results(tmp_path):
    retriever = make_retriever(tmp_path)

    results = retriever.search(
        "How do I divide a line into equal parts?",
        limit=1,
    )

    assert len(results) == 1
    result = results[0]
    assert isinstance(result, RetrievedChunk)
    assert result.content
    assert result.procedure_steps == ["Draw an auxiliary line.", "Draw parallel construction lines."]
    assert result.source_id == "S3-B"
    assert result.page_number == 13


def test_dividing_line_is_top_result():
    retriever = KnowledgeRetriever()

    results = retriever.search(
        "How do I divide a line into equal parts?",
        top_k=3,
    )

    assert results[0].id == "KU-0006"
    assert results[0].title == "Dividing a Line into Equal Parts"


def test_retrieval_results_have_similarity(tmp_path):
    retriever = make_retriever(tmp_path)

    results = retriever.search(
        "What is a line?",
        limit=1,
    )

    for result in results:
        assert isinstance(result.score, float)


def test_empty_query_is_rejected(tmp_path):
    retriever = make_retriever(tmp_path)

    try:
        retriever.search("")
        assert False
    except ValueError:
        pass
