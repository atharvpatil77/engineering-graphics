"""Provider-neutral contracts for future experiments."""

from typing import Protocol


class LLMProvider(Protocol):
    """A configurable text-generation provider."""

    def generate(self, prompt: str) -> str: ...


class EmbeddingProvider(Protocol):
    """A configurable embedding provider."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...
