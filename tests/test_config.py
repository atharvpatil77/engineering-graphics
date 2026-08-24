from engineering_graphics_ai.config import Settings
from engineering_graphics_ai.embeddings.embedder import DEFAULT_MODEL_NAME


def test_embedding_model_is_explicitly_configured() -> None:
    settings = Settings(embedding_model="test/embedding-model")

    assert settings.embedding_model == "test/embedding-model"
    assert DEFAULT_MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# llm_timeout — new tests (Batch 1)
# ---------------------------------------------------------------------------

def test_llm_timeout_defaults_to_sixty_seconds() -> None:
    """When not configured, llm_timeout defaults to 60 s."""
    settings = Settings()

    assert settings.llm_timeout == 60.0


def test_llm_timeout_can_be_overridden() -> None:
    """llm_timeout can be set to any positive float."""
    settings = Settings(llm_timeout=30.0)

    assert settings.llm_timeout == 30.0


def test_llm_timeout_via_env_var(monkeypatch) -> None:
    """EGAI_LLM_TIMEOUT is picked up from the environment."""
    monkeypatch.setenv("EGAI_LLM_TIMEOUT", "120")
    settings = Settings()

    assert settings.llm_timeout == 120.0


def test_llm_timeout_zero_or_negative_is_rejected() -> None:
    """A timeout <= 0 is invalid and must be rejected by Settings."""
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(llm_timeout=0)

    with pytest.raises(ValidationError):
        Settings(llm_timeout=-5.0)
