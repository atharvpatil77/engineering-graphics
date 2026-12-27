"""Central, environment-driven project configuration."""

import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings. Secrets are supplied through environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="EGAI_", extra="ignore")

    llm_provider: str = "mock"
    llm_model: str | None = None
    api_key: str | None = Field(
        default_factory=lambda: os.getenv("EGAI_API_KEY") or os.getenv("GEMINI_API_KEY"),
        repr=False,
    )
    llm_timeout: float = Field(
        default=60.0,
        gt=0,
        description="HTTP request timeout in seconds for the configured LLM provider (EGAI_LLM_TIMEOUT).",
    )
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    enable_reranker: bool = Field(
        default=False,
        description="Optional CrossEncoder reranking (EGAI_ENABLE_RERANKER). Disabled by default based on 98-Q benchmark latency/quality.",
    )
    dataset_version: str = "0.1.0"
    log_level: str = "INFO"


settings = Settings()

