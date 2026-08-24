import json

import numpy as np
import pytest

from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeUnit
from engineering_graphics_ai.embeddings.build_index import build_index, knowledge_corpus_hash
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever


class FakeEmbedder:
    model_name = "test/fake-embedder"

    def embed_text(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def write_corpus(knowledge_root) -> None:
    unit = KnowledgeUnit(
        id="KU-9997", knowledge_type="definition", title="Test unit", content="Test engineering content.",
        module_id="M1", topic_id="M1-T01", source_id="S3-B", document_id="test-document",
        content_unit_id="test-document:page:001", page_number=1,
    )
    target = knowledge_root / "test" / "knowledge_units.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(unit.model_dump(mode="json")) + "\n", encoding="utf-8")


def test_manifest_is_created_and_corpus_hash_is_stable(tmp_path) -> None:
    knowledge_root = tmp_path / "knowledge"
    embeddings_root = tmp_path / "embeddings"
    write_corpus(knowledge_root)
    original_hash = knowledge_corpus_hash(knowledge_root)
    manifest = build_index(knowledge_root, embeddings_root, FakeEmbedder())

    stored = json.loads((embeddings_root / "manifest.json").read_text(encoding="utf-8"))
    assert stored == manifest
    assert stored["embedding_model"] == "test/fake-embedder"
    assert stored["embedding_dimension"] == 2
    assert stored["knowledge_unit_count"] == 1
    assert stored["normalization_policy"] == "l2_normalized_sentence_transformer_embeddings"
    assert stored["knowledge_corpus_hash"] == original_hash == knowledge_corpus_hash(knowledge_root)


def test_retriever_validates_manifest_metadata_and_counts(tmp_path) -> None:
    knowledge_root = tmp_path / "knowledge"
    embeddings_root = tmp_path / "embeddings"
    write_corpus(knowledge_root)
    build_index(knowledge_root, embeddings_root, FakeEmbedder())
    retriever = KnowledgeRetriever(
        embeddings_root / "embeddings.npy", embeddings_root / "metadata.json", embeddings_root / "manifest.json",
        FakeEmbedder(), knowledge_root,
    )

    result = retriever.search("test", limit=1)[0]
    assert result.content == "Test engineering content."
    assert np.load(embeddings_root / "embeddings.npy").shape == (1, 2)


def test_retriever_rejects_embedding_metadata_count_mismatch(tmp_path) -> None:
    knowledge_root = tmp_path / "knowledge"
    embeddings_root = tmp_path / "embeddings"
    write_corpus(knowledge_root)
    build_index(knowledge_root, embeddings_root, FakeEmbedder())
    (embeddings_root / "metadata.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="Embedding count does not match metadata"):
        KnowledgeRetriever(
            embeddings_root / "embeddings.npy", embeddings_root / "metadata.json", embeddings_root / "manifest.json",
            FakeEmbedder(), knowledge_root,
        )


def test_stale_corpus_hash_raises_actionable_error(tmp_path) -> None:
    """When the corpus changes after the index is built, the error message tells the user
    exactly what command to run to fix the stale index."""
    knowledge_root = tmp_path / "knowledge"
    embeddings_root = tmp_path / "embeddings"
    write_corpus(knowledge_root)
    build_index(knowledge_root, embeddings_root, FakeEmbedder())

    # Add a new unit to the corpus after the index was built.
    extra_unit = KnowledgeUnit(
        id="KU-9996",
        knowledge_type="definition",
        title="Extra unit added after index build",
        content="Extra content that was not in the corpus when the index was built.",
        module_id="M1",
        topic_id="M1-T01",
        source_id="S3-B",
        document_id="test-document",
        content_unit_id="test-document:page:002",
        page_number=2,
    )
    corpus_file = knowledge_root / "test" / "knowledge_units.jsonl"
    with corpus_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(extra_unit.model_dump(mode="json")) + "\n")

    with pytest.raises(ValueError, match="Embedding index is stale"):
        KnowledgeRetriever(
            embeddings_root / "embeddings.npy",
            embeddings_root / "metadata.json",
            embeddings_root / "manifest.json",
            FakeEmbedder(),
            knowledge_root,
        )


def test_stale_error_message_contains_rebuild_command(tmp_path) -> None:
    """The stale-index ValueError includes the exact rebuild command for copy-paste."""
    knowledge_root = tmp_path / "knowledge"
    embeddings_root = tmp_path / "embeddings"
    write_corpus(knowledge_root)
    build_index(knowledge_root, embeddings_root, FakeEmbedder())

    # Mutate corpus.
    extra_unit = KnowledgeUnit(
        id="KU-9995",
        knowledge_type="concept",
        title="Another extra unit",
        content="Additional content.",
        module_id="M1",
        topic_id="M1-T01",
        source_id="S3-B",
        document_id="test-document",
        content_unit_id="test-document:page:003",
        page_number=3,
    )
    corpus_file = knowledge_root / "test" / "knowledge_units.jsonl"
    with corpus_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(extra_unit.model_dump(mode="json")) + "\n")

    try:
        KnowledgeRetriever(
            embeddings_root / "embeddings.npy",
            embeddings_root / "metadata.json",
            embeddings_root / "manifest.json",
            FakeEmbedder(),
            knowledge_root,
        )
    except ValueError as exc:
        message = str(exc)
        assert "stale" in message
        assert "build_index" in message
    else:
        pytest.fail("Expected ValueError was not raised.")
