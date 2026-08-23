"""Provider-independent, end-to-end grounded RAG answer generation."""

from dataclasses import dataclass, field

from engineering_graphics_ai.models.interfaces import LLMProvider
from engineering_graphics_ai.rag.context import build_context
from engineering_graphics_ai.rag.prompt import Prompt, build_prompt
from engineering_graphics_ai.retrieval.interfaces import RetrievedChunk, Retriever


class RAGGenerationError(RuntimeError):
    """Raised when a configured LLM provider cannot generate an answer."""


@dataclass(frozen=True)
class RAGGeneration:
    """Inspectable output of one grounded generation request."""

    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    context: str = ""
    prompt: Prompt | None = None


class FakeLLMProvider:
    """Deterministic provider for tests and credential-free local wiring checks."""

    def __init__(self, response: str = "Fake grounded response.", error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


class RAGGenerator:
    """Connect retrieval, context, prompt construction, and a configured LLM provider."""

    def __init__(
        self,
        retriever: Retriever,
        provider: LLMProvider,
        max_context_chars: int = 12_000,
    ) -> None:
        self.retriever = retriever
        self.provider = provider
        self.max_context_chars = max_context_chars

    def generate(self, question: str, limit: int = 5) -> RAGGeneration:
        """Generate an answer without changing or rewriting retrieved knowledge."""
        chunks = self.retriever.search(question, limit=limit)
        context = build_context(chunks)
        prompt = build_prompt(question, context, self.max_context_chars)
        try:
            answer = self.provider.generate(prompt.full_prompt)
        except Exception as exc:
            raise RAGGenerationError("LLM provider generation failed.") from exc
        return RAGGeneration(answer=answer, retrieved_chunks=chunks, context=context, prompt=prompt)

    def generate_answer(self, question: str, limit: int = 5) -> str:
        """Return only the provider answer for callers that do not need diagnostics."""
        return self.generate(question, limit=limit).answer
