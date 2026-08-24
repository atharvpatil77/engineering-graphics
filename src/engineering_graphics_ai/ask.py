from __future__ import annotations

import argparse
import sys

from engineering_graphics_ai.config import Settings
from engineering_graphics_ai.rag.generator import RAGGenerator
from engineering_graphics_ai.retrieval.hybrid import HybridKnowledgeRetriever
from engineering_graphics_ai.retrieval.interfaces import Retriever
from engineering_graphics_ai.retrieval.reranker import CrossEncoderReranker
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

    retrieval_group = parser.add_mutually_exclusive_group()
    retrieval_group.add_argument(
        "--dense",
        action="store_true",
        help="Use first-stage dense vector retrieval only.",
    )
    retrieval_group.add_argument(
        "--hybrid",
        action="store_true",
        help="Use hybrid dense + lexical orientation scoring.",
    )
    retrieval_group.add_argument(
        "--rerank",
        action="store_true",
        help="Use full production Hybrid + Cross-Encoder reranking (default).",
    )

    return parser


def build_retriever(mode: str) -> tuple[Retriever, str]:
    """Build the selected retriever instance."""
    if mode == "dense":
        return KnowledgeRetriever(), "Dense Vector"
    if mode == "hybrid":
        return HybridKnowledgeRetriever(), "Hybrid (Dense + Lexical)"
    # Default: hybrid + neural reranker
    reranker = CrossEncoderReranker()
    return HybridKnowledgeRetriever(reranker=reranker), "Hybrid + Neural Cross-Encoder Reranker"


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
        model = settings.llm_model or "gemini-3.5-flash-lite"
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

    if args.dense:
        mode = "dense"
    elif args.hybrid:
        mode = "hybrid"
    else:
        mode = "rerank"

    try:
        retriever, mode_label = build_retriever(mode)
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

    print("\nRETRIEVAL PIPELINE")
    print("==================")
    print(f"Mode: {mode_label}")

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