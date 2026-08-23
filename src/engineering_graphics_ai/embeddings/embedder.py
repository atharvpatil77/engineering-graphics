"""Embedding utilities for Engineering Graphics knowledge retrieval."""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

from engineering_graphics_ai.config import settings

DEFAULT_MODEL_NAME = settings.embedding_model


class KnowledgeEmbedder:
    """Generate vector embeddings for Engineering Graphics text."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text string."""
        if not text.strip():
            raise ValueError("Cannot embed empty text.")

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
        )

        return embedding.tolist()

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple text strings."""
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed empty text.")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
        )

        return embeddings.tolist()
