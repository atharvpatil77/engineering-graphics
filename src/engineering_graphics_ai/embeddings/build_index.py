"""Build a local embedding index from Engineering Graphics knowledge units."""

from __future__ import annotations

import json
import hashlib
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from engineering_graphics_ai.dataset.knowledge_schema import KnowledgeUnit
from engineering_graphics_ai.embeddings.embedder import KnowledgeEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[3]

KNOWLEDGE_ROOT = PROJECT_ROOT / "data" / "knowledge"
EMBEDDINGS_ROOT = PROJECT_ROOT / "data" / "embeddings"

EMBEDDINGS_FILE = EMBEDDINGS_ROOT / "embeddings.npy"
METADATA_FILE = EMBEDDINGS_ROOT / "metadata.json"
MANIFEST_FILE = EMBEDDINGS_ROOT / "manifest.json"
INDEX_FORMAT_VERSION = "1"
NORMALIZATION_POLICY = "l2_normalized_sentence_transformer_embeddings"


def load_knowledge_units(knowledge_root: Path = KNOWLEDGE_ROOT) -> list[KnowledgeUnit]:
    """Load all validated knowledge units from JSONL files."""

    units: list[KnowledgeUnit] = []

    for path in sorted(knowledge_root.rglob("*.jsonl")):
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                units.append(KnowledgeUnit.model_validate(record))
            except Exception as exc:
                raise ValueError(
                    f"Invalid knowledge unit in {path} "
                    f"at line {line_number}: {exc}"
                ) from exc

    return units


def knowledge_corpus_hash(knowledge_root: Path = KNOWLEDGE_ROOT) -> str:
    """Return a stable digest of the exact JSONL corpus used to build an index."""
    digest = hashlib.sha256()
    for path in sorted(knowledge_root.rglob("*.jsonl")):
        digest.update(path.relative_to(knowledge_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def knowledge_unit_to_text(unit: KnowledgeUnit) -> str:
    """Convert a KnowledgeUnit into text suitable for embedding."""

    concepts = ", ".join(unit.key_concepts)

    procedure = "\n".join(
        f"{index}. {step}"
        for index, step in enumerate(unit.procedure_steps, start=1)
    )

    mistakes = "\n".join(
        f"- {mistake}"
        for mistake in unit.common_mistakes
    )

    return (
        f"Title: {unit.title}\n"
        f"Content: {unit.content}\n"
        f"Key concepts: {concepts}\n"
        f"Procedure steps:\n{procedure}\n"
        f"Common mistakes:\n{mistakes}"
    )


def _metadata_for_units(units: list[KnowledgeUnit]) -> list[dict]:
    return [
        {
            "id": unit.id,
            "knowledge_type": unit.knowledge_type.value,
            "title": unit.title,
            "content": unit.content,
            "module_id": unit.module_id,
            "topic_id": unit.topic_id,
            "subtopic_id": unit.subtopic_id,
            "key_concepts": unit.key_concepts,
            "procedure_steps": unit.procedure_steps,
            "common_mistakes": unit.common_mistakes,
            "visual_reference": unit.visual_reference,
            "source_id": unit.source_id,
            "document_id": unit.document_id,
            "content_unit_id": unit.content_unit_id,
            "page_number": unit.page_number,
            "source_url": unit.source_url,
        }
        for unit in units
    ]


def _atomic_write_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        temporary_path = Path(handle.name)
    os.replace(temporary_path, path)


def _atomic_write_npy(path: Path, matrix: np.ndarray) -> None:
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=path.parent, suffix=".npy") as handle:
        temporary_path = Path(handle.name)
    try:
        np.save(temporary_path, matrix)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_index(
    knowledge_root: Path = KNOWLEDGE_ROOT,
    embeddings_root: Path = EMBEDDINGS_ROOT,
    embedder: KnowledgeEmbedder | None = None,
) -> dict:
    """Generate embeddings and complete retrieval metadata."""

    units = load_knowledge_units(knowledge_root)

    if not units:
        raise RuntimeError("No knowledge units found.")

    texts = [
        knowledge_unit_to_text(unit)
        for unit in units
    ]

    print(f"Loaded {len(units)} knowledge units.")
    print("Generating embeddings...")

    active_embedder = embedder or KnowledgeEmbedder()

    embeddings = active_embedder.embed_texts(texts)

    matrix = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if matrix.ndim != 2 or len(matrix) != len(units):
        raise ValueError("Embedding matrix must contain one vector per knowledge unit.")

    embeddings_root.mkdir(
        parents=True,
        exist_ok=True,
    )
    embeddings_file = embeddings_root / EMBEDDINGS_FILE.name
    metadata_file = embeddings_root / METADATA_FILE.name
    manifest_file = embeddings_root / MANIFEST_FILE.name
    metadata = _metadata_for_units(units)
    manifest = {
        "format_version": INDEX_FORMAT_VERSION,
        "embedding_model": active_embedder.model_name,
        "embedding_dimension": int(matrix.shape[1]),
        "knowledge_unit_count": len(units),
        "normalization_policy": NORMALIZATION_POLICY,
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
        "knowledge_corpus_hash": knowledge_corpus_hash(knowledge_root),
    }
    _atomic_write_npy(embeddings_file, matrix)
    _atomic_write_json(metadata_file, metadata)
    _atomic_write_json(manifest_file, manifest)

    print(f"Created embedding matrix: {matrix.shape}")
    print(f"Wrote embeddings to: {embeddings_file}")
    print(f"Wrote metadata to: {metadata_file}")
    print(f"Wrote manifest to: {manifest_file}")
    return manifest


if __name__ == "__main__":
    build_index()
