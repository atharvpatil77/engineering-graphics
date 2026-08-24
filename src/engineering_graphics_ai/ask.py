"""Command-line interface for the Engineering Graphics AI RAG system."""

from __future__ import annotations

import argparse
import sys

from engineering_graphics_ai.config import Settings
from engineering_graphics_ai.rag.generator import RAGGenerator
from engineering_graphics_ai.retrieval.retriever import KnowledgeRetriever


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Ask the Engineering Graphics AI a grounded question."
    )

    parser.add_argument(
        "question",
        help="Engineering Graphics question to answer.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of knowledge units to retrieve (default: 5).",
    )

    return parser


def build_provider(settings: Settings):
    """Build the configured LLM provider.

    Supported values for EGAI_LLM_PROVIDER:
        mock    — FakeLLMProvider (default; no API key required)
        gemini  — Google Gemini Developer REST API (requires EGAI_API_KEY)
    """
    from engineering_graphics_ai.rag.generator import FakeLLMProvider

    provider_name = settings.llm_provider.lower()

    if provider_name == "mock":
        return FakeLLMProvider(
            response=(
                "Mock provider is active. "
                "Retrieval and prompt construction are working, "
                "but no real LLM provider has been configured yet."
            )
        )

    if provider_name == "gemini":
        from engineering_graphics_ai.models.gemini import (
            ConfigurationError,
            GeminiProvider,
        )
        if not settings.api_key:
            raise ConfigurationError(
                "EGAI_API_KEY must be set when EGAI_LLM_PROVIDER=gemini. "
                "Obtain a free key at https://aistudio.google.com/app/apikey"
            )
        model = settings.llm_model or "gemini-2.0-flash"
        return GeminiProvider(api_key=settings.api_key, model=model, timeout=settings.llm_timeout)

    raise RuntimeError(
        f"Unsupported LLM provider: {settings.llm_provider!r}. "
        "Supported providers: 'mock', 'gemini'."
    )


def main() -> int:
    """Run one Engineering Graphics question through the RAG pipeline."""
    parser = build_parser()
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be at least 1")

    settings = Settings()

    try:
        retriever = KnowledgeRetriever()
        provider = build_provider(settings)

        generator = RAGGenerator(
            retriever=retriever,
            provider=provider,
        )

        result = generator.generate(
            question=args.question,
            limit=args.limit,
        )

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\nANSWER")
    print("======")
    print(result.answer)

    print("\nSOURCES")
    print("=======")

    if not result.retrieved_chunks:
        print("No relevant knowledge units were retrieved.")
        return 0

    for chunk in result.retrieved_chunks:
        print(
            f"- {chunk.title} "
            f"(source={chunk.source_id}, "
            f"page={chunk.page_number})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())