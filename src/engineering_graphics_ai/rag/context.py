"""Build grounded LLM context from retrieved Engineering Graphics knowledge."""

from __future__ import annotations

from collections.abc import Mapping

from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk


def _as_retrieved_chunk(result: RetrievedChunk | Mapping[str, object]) -> RetrievedChunk:
    if isinstance(result, RetrievedChunk):
        return result
    return RetrievedChunk.model_validate(result)


def build_context(results: list[RetrievedChunk | Mapping[str, object]]) -> str:
    """Convert retrieved knowledge units into structured RAG context."""

    if not results:
        return "No relevant Engineering Graphics knowledge was retrieved."

    sections: list[str] = []

    for rank, item in enumerate(results, start=1):
        result = _as_retrieved_chunk(item)
        lines = [
            f"[Knowledge {rank}]\n"
            f"ID: {result.id}",
            f"Title: {result.title}",
            f"Type: {result.knowledge_type.value}",
            f"Module: {result.module_id or ''}",
            f"Topic: {result.topic_id or ''}",
            "",
            "Content:",
            result.content,
        ]
        if result.key_concepts:
            lines.extend(["", "Key concepts:", ", ".join(result.key_concepts)])
        if result.procedure_steps:
            lines.extend(["", "Procedure:"])
            lines.extend(f"{number}. {step}" for number, step in enumerate(result.procedure_steps, start=1))
        if result.common_mistakes:
            lines.extend(["", "Common mistakes:"])
            lines.extend(f"- {mistake}" for mistake in result.common_mistakes)
        lines.extend([
            "",
            f"Source: {result.source_id}",
            f"Document: {result.document_id}",
            f"Page: {result.page_number}",
        ])
        if result.source_url:
            lines.append(f"Source URL: {result.source_url}")

        sections.append("\n".join(lines))

    return "\n".join(sections)
