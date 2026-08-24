"""Similarity-based retrieval for Engineering Graphics knowledge."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from engineering_graphics_ai.embeddings.embedder import KnowledgeEmbedder
from engineering_graphics_ai.embeddings.build_index import KNOWLEDGE_ROOT, MANIFEST_FILE, knowledge_corpus_hash
from engineering_graphics_ai.retrieval.interfaces import Reranker, RetrievedChunk


PROJECT_ROOT = Path(__file__).resolve().parents[3]

EMBEDDINGS_ROOT = PROJECT_ROOT / "data" / "embeddings"

EMBEDDINGS_FILE = EMBEDDINGS_ROOT / "embeddings.npy"
METADATA_FILE = EMBEDDINGS_ROOT / "metadata.json"


class KnowledgeRetriever:
    """Retrieve Engineering Graphics knowledge using vector similarity."""

    def __init__(
        self,
        embeddings_file: Path = EMBEDDINGS_FILE,
        metadata_file: Path = METADATA_FILE,
        manifest_file: Path | None = None,
        embedder: KnowledgeEmbedder | None = None,
        knowledge_root: Path = KNOWLEDGE_ROOT,
        reranker: Reranker | None = None,
        rerank_depth: int | None = None,
    ) -> None:
        if not embeddings_file.exists():
            raise FileNotFoundError(
                f"Embeddings file not found: {embeddings_file}"
            )

        if not metadata_file.exists():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_file}"
            )

        self.embeddings = np.load(embeddings_file)

        self.metadata = json.loads(
            metadata_file.read_text(encoding="utf-8")
        )

        if len(self.embeddings) != len(self.metadata):
            raise ValueError(
                "Embedding count does not match metadata count."
            )

        if self.embeddings.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional matrix.")

        resolved_manifest = manifest_file
        if resolved_manifest is None and embeddings_file == EMBEDDINGS_FILE:
            resolved_manifest = MANIFEST_FILE
        if resolved_manifest is not None:
            self._validate_manifest(resolved_manifest, knowledge_root)

        self.embedder = embedder or KnowledgeEmbedder()
        self.reranker = reranker
        self.rerank_depth = rerank_depth

    def _validate_manifest(self, manifest_file: Path, knowledge_root: Path) -> None:
        if not manifest_file.exists():
            raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

        if manifest.get("knowledge_unit_count") != len(self.metadata):
            raise ValueError("Manifest knowledge-unit count does not match metadata.")
        if manifest.get("embedding_dimension") != int(self.embeddings.shape[1]):
            raise ValueError("Manifest embedding dimension does not match embeddings.")
        if manifest.get("knowledge_corpus_hash") != knowledge_corpus_hash(knowledge_root):
            raise ValueError(
                "Embedding index is stale — the knowledge corpus has changed since "
                "the index was built.  Rebuild it with:\n"
                "    python -m engineering_graphics_ai.embeddings.build_index"
            )
        self.manifest = manifest

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        top_k: int | None = None,
        reranker: Reranker | None = None,
        rerank_depth: int | None = None,
    ) -> list[RetrievedChunk]:
        """Return the most relevant knowledge units for a query.

        Args:
            query: The user's query.
            limit: Final number of ranked chunks to return.
            top_k: Legacy alias for limit.
            reranker: Optional second-stage reranker (overrides instance reranker).
            rerank_depth: Number of first-stage dense candidates to feed into the reranker.
        """

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k is not None:
            limit = top_k
        if limit < 1:
            raise ValueError("limit must be at least 1.")

        active_reranker = reranker or self.reranker
        active_depth = rerank_depth or self.rerank_depth
        initial_limit = max(limit, active_depth or limit) if active_reranker else limit

        query_embedding = np.asarray(
            self.embedder.embed_text(query),
            dtype=np.float32,
        )

        # Embeddings are normalized, so dot product equals cosine similarity.
        scores = self.embeddings @ query_embedding

        ranked_indices = np.argsort(scores)[::-1][:initial_limit]

        results: list[RetrievedChunk] = []

        for index in ranked_indices:
            result = RetrievedChunk.model_validate({
                **self.metadata[index],
                "score": float(scores[index]),
            })
            results.append(result)

        if active_reranker is not None:
            reranked = active_reranker.rerank(query, results)
            return reranked[:limit]

        return results
