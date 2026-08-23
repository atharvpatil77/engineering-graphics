from engineering_graphics_ai.config import Settings
from engineering_graphics_ai.embeddings.embedder import DEFAULT_MODEL_NAME


def test_embedding_model_is_explicitly_configured() -> None:
    settings = Settings(embedding_model="test/embedding-model")

    assert settings.embedding_model == "test/embedding-model"
    assert DEFAULT_MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
