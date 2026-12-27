"""Unit and integration tests for the Engineering Graphics AI Web Application."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.service import (
    INSUFFICIENT_KNOWLEDGE_RESPONSE,
    NON_EG_RESPONSE,
    AIService,
    get_ai_service,
)
from engineering_graphics_ai.config import Settings
from engineering_graphics_ai.models.gemini import ConfigurationError, GeminiProvider, LLMProviderError
from engineering_graphics_ai.rag.generator import FakeLLMProvider, RAGGenerationError


@pytest.fixture
def client() -> TestClient:
    """Create a TestClient for FastAPI."""
    return TestClient(app)


@pytest.fixture
def mock_service():
    """Return an AIService with a deterministic FakeLLMProvider and no real API calls."""
    svc = AIService(override_settings=Settings(llm_provider="mock", api_key=None))
    return svc


class TestWebPages:
    """Test web page HTML endpoints."""

    def test_root_landing_page(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "ENGINEERING GRAPHICS AI" in response.text
        assert "Explore Engineering Graphics" in response.text

    def test_chat_workstation_page(self, client: TestClient) -> None:
        response = client.get("/chat")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "AI Workstation" in response.text
        assert "messages-container" in response.text

    def test_architecture_page(self, client: TestClient) -> None:
        response = client.get("/architecture")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "System Architecture" in response.text
        assert "Cross-Encoder Reranking" in response.text


class TestAPIEndpoints:
    """Test JSON API endpoints."""

    def test_api_health(self, client: TestClient) -> None:
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "online"
        assert data["knowledge_units_indexed"] == 141

    def test_api_topics(self, client: TestClient) -> None:
        response = client.get("/api/topics")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 6
        assert data[0]["title"] == "Projections"
        assert data[1]["title"] == "Isometric"
        assert data[2]["title"] == "Engineering Curves"

    def test_api_chat_valid_eg_question(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        """Deterministic contract test isolated from live Gemini network timeouts."""
        from app import routes as routes_mod

        class _DeterministicService:
            def answer_question(self, question: str) -> dict[str, object]:
                assert "isometric scale" in question.lower()
                return {
                    "answer": "An isometric scale reduces true lengths by cos(45)/cos(30) ≈ 0.816.",
                    "status": "ok",
                }

        monkeypatch.setattr(routes_mod, "get_ai_service", lambda: _DeterministicService())
        response = client.post("/api/chat", json={"question": "What is an isometric scale?"})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert len(data["answer"]) > 20

    def test_chat_ui_exposes_multimodal_controls_and_v21_labels(self, client: TestClient) -> None:
        response = client.get("/chat")
        assert response.status_code == 200
        html = response.text
        assert "attach-btn" in html
        assert "attachment-input" in html
        assert "attachment-bar" in html
        assert "EG-AI CORE v2.1" in html
        assert "80 AutoCAD PROCS" in html
        assert 'href="/viewer"' in html

    def test_api_image_chat_default_prompt_and_retrieval(self, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
        import io
        from PIL import Image
        from app import routes as routes_mod

        class _StubChunk:
            id = "KU-0001"
            title = "Isometric Projection"
            content = "Isometric scale ratio is 0.816."

        class _StubRetriever:
            def search(self, query: str, top_k: int = 4):
                return [_StubChunk()]

        class _StubProvider:
            def generate_multimodal(self, prompt: str, images: list[tuple[bytes, str]]) -> str:
                assert len(images) == 1
                assert "KU-0001" in prompt
                return "OBSERVED: Outer rectangle and circle. Suggested AutoCAD: RECTANG, CIRCLE."

        class _StubService:
            provider_mode = "gemini"
            retriever = _StubRetriever()
            provider = _StubProvider()

        monkeypatch.setattr(routes_mod, "get_ai_service", lambda: _StubService())
        img = Image.new("RGB", (240, 180), (255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        res = client.post(
            "/api/image_chat",
            files={"file": ("sketch.png", buf.getvalue(), "image/png")},
            data={"question": ""},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["source"] == "live_gemini_multimodal_rag"
        assert "KU-0001" in data["retrieved_ku_ids"]
        assert "OBSERVED:" in data["answer"]

    def test_api_chat_non_eg_question(self, client: TestClient) -> None:
        response = client.post("/api/chat", json={"question": "Who was the first president of France?"})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert NON_EG_RESPONSE in data["answer"]

    def test_api_chat_empty_question(self, client: TestClient) -> None:
        response = client.post("/api/chat", json={"question": ""})
        assert response.status_code == 422  # Pydantic validation error


class TestDomainClassifier:
    """Test the Engineering Graphics domain classification helper."""

    def test_eg_query_detection(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("What is a cycloid?") is True
        assert service.is_engineering_graphics_query("Explain projection of a line on HP and VP") is True
        assert service.is_engineering_graphics_query("How to draw isometric scale") is True
        assert service.is_engineering_graphics_query("Development of cone surface") is True

    def test_non_eg_query_detection(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("What is the weather today?") is False
        assert service.is_engineering_graphics_query("Write python code to sort list") is False
        assert service.is_engineering_graphics_query("Tell me a funny joke") is False


# =============================================================================
# DOMAIN GUARD & ROUTING REGRESSION TESTS
# =============================================================================

class TestDomainClassifierRegression:
    """
    Regression tests verifying that valid EG questions are not incorrectly
    rejected, and that off-topic questions are still blocked.
    """

    def test_isometric_view_is_eg(self) -> None:
        """'What is an isometric view?' must reach the answer-generation path."""
        service = get_ai_service()
        assert service.is_engineering_graphics_query("What is an isometric view?") is True

    def test_isometric_scale_is_eg(self) -> None:
        """'What is an isometric scale?' must reach the answer-generation path."""
        service = get_ai_service()
        assert service.is_engineering_graphics_query("What is an isometric scale?") is True

    def test_draw_circle_is_eg(self) -> None:
        """'How to draw a circle?' must NOT be rejected as non-EG."""
        service = get_ai_service()
        assert service.is_engineering_graphics_query("How to draw a circle?") is True
        assert service.is_engineering_graphics_query("how to draw circle") is True

    def test_cycloid_is_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("What is a cycloid?") is True

    def test_projection_of_line_is_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("Explain projection of a line.") is True

    def test_semicircle_method_is_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("Explain the semicircle method.") is True

    def test_capital_of_france_is_not_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("What is the capital of France?") is False

    def test_president_question_is_not_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("Who was the first president of the USA?") is False

    def test_bitcoin_is_not_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("What is the current bitcoin price?") is False

    def test_hello_is_not_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("hello") is False

    def test_empty_query_is_not_eg(self) -> None:
        service = get_ai_service()
        assert service.is_engineering_graphics_query("") is False


# =============================================================================
# ANSWER GENERATION, ERROR PROPAGATION & MODE TESTS
# =============================================================================

class TestAnswerGenerationRegression:
    """
    Regression tests verifying that different EG questions receive different
    answers, and that mock provider behavior is separately testable.
    """

    def test_different_questions_get_different_answers(self, mock_service: AIService) -> None:
        """Different EG questions must NOT all return the same generic answer."""
        response_a = "Isometric view explanation here."
        response_b = "Cycloid construction procedure here."

        mock_service.generator.provider = FakeLLMProvider(response=response_a)
        ans_iso = mock_service.answer_question("What is an isometric view?")

        mock_service.generator.provider = FakeLLMProvider(response=response_b)
        ans_cyc = mock_service.answer_question("What is a cycloid?")

        # Answers must not be identical
        assert ans_iso["answer"] != ans_cyc["answer"]

    def test_isometric_view_reaches_rag_path(self, mock_service: AIService) -> None:
        """'What is an isometric view?' must use live_rag or mock, not be rejected."""
        unique_answer = "UNIQUE_ISOMETRIC_VIEW_ANSWER_FOR_TEST"
        mock_service.generator.provider = FakeLLMProvider(response=unique_answer)
        result = mock_service.answer_question("What is an isometric view?")
        assert result["status"] == "ok"
        assert result["answer"] == unique_answer

    def test_isometric_scale_reaches_rag_path(self, mock_service: AIService) -> None:
        """'What is an isometric scale?' must use live_rag or mock, not be rejected."""
        unique_answer = "UNIQUE_ISOMETRIC_SCALE_ANSWER_FOR_TEST"
        mock_service.generator.provider = FakeLLMProvider(response=unique_answer)
        result = mock_service.answer_question("What is an isometric scale?")
        assert result["status"] == "ok"
        assert result["answer"] == unique_answer

    def test_draw_circle_reaches_rag_path(self, mock_service: AIService) -> None:
        """'How to draw a circle?' must not be rejected and must reach RAG."""
        unique_answer = "UNIQUE_DRAW_CIRCLE_ANSWER_FOR_TEST"
        mock_service.generator.provider = FakeLLMProvider(response=unique_answer)
        result = mock_service.answer_question("How to draw a circle?")
        assert result["status"] == "ok"
        # Must NOT be the non-EG response
        assert result["answer"] != NON_EG_RESPONSE
        assert result["answer"] == unique_answer

    def test_non_eg_question_returns_non_eg_response(self, mock_service: AIService) -> None:
        """Out-of-domain questions must still return the NON_EG_RESPONSE."""
        result = mock_service.answer_question("What is the capital of France?")
        assert result["answer"] == NON_EG_RESPONSE

    def test_insufficient_knowledge_fallback(self, mock_service: AIService) -> None:
        """When the RAG generator returns an insufficient-knowledge signal, use fallback."""
        mock_service.generator.provider = FakeLLMProvider(
            response="The available knowledge is insufficient to answer this question."
        )
        result = mock_service.answer_question("What is an isometric view?")
        assert result["status"] == "ok"
        assert result["answer"] == INSUFFICIENT_KNOWLEDGE_RESPONSE

    def test_api_response_contains_actual_answer(self, client: TestClient) -> None:
        """The /api/chat JSON response must contain the 'answer' field with content."""
        resp = client.post("/api/chat", json={"question": "What is an isometric scale?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert len(data["answer"]) > 20

    def test_mock_provider_used_separately(self, mock_service: AIService) -> None:
        """Mock provider returns its configured response, not a real API call."""
        expected = "Mock EG answer about circles and projections."
        mock_service.generator.provider = FakeLLMProvider(response=expected)
        result = mock_service.answer_question("What is a cycloid?")
        assert result["answer"] == expected

    def test_task14_cache_not_used_in_live_production(self, mock_service: AIService) -> None:
        """The Task-14 evaluation cache must NOT bypass live RAG generation in production."""
        # Query that exists in task14_answer_cache.json
        q = "What is an isometric scale and how is its ratio derived?"
        fresh_response = "LIVE_GENERATION_NOT_CACHED_TASK14"
        mock_service.generator.provider = FakeLLMProvider(response=fresh_response)

        result = mock_service.answer_question(q)
        assert result["status"] == "ok"
        assert result["answer"] == fresh_response
        assert result.get("source") == "live_rag"

    def test_provider_failure_distinguished_from_insufficient_knowledge(
        self, mock_service: AIService
    ) -> None:
        """Upstream network/provider failures must return provider_error, not insufficient knowledge."""
        mock_service.generator.provider = FakeLLMProvider(
            error=LLMProviderError("Connection refused by remote host")
        )
        result = mock_service.answer_question("What is an isometric view?")
        assert result["status"] == "provider_error"
        assert result["answer"] != INSUFFICIENT_KNOWLEDGE_RESPONSE
        assert "provider error" in result["answer"].lower()

    def test_rate_limit_error_distinguished_from_insufficient_knowledge(
        self, mock_service: AIService
    ) -> None:
        """HTTP 429 / rate limit errors must return rate_limited status, not insufficient knowledge."""
        mock_service.generator.provider = FakeLLMProvider(
            error=LLMProviderError("Gemini API returned HTTP 429: Resource has been exhausted (quota limit)")
        )
        result = mock_service.answer_question("What is an isometric scale?")
        assert result["status"] == "rate_limited"
        assert result["answer"] != INSUFFICIENT_KNOWLEDGE_RESPONSE
        assert "rate limit" in result["answer"].lower()

    def test_configuration_error_when_gemini_unconfigured(self) -> None:
        """When Gemini provider is selected without API key, an explicit error is returned."""
        svc = AIService(override_settings=Settings(llm_provider="gemini", api_key=None))
        assert svc.provider_mode == "unconfigured_gemini"

        result = svc.answer_question("What is a cycloid?")
        assert result["status"] == "configuration_error"
        assert "API key" in result["answer"]

    def test_explicit_provider_modes(self) -> None:
        """Verify explicit provider mode settings."""
        # 1. Mock mode
        mock_svc = AIService(override_settings=Settings(llm_provider="mock", api_key=None))
        assert mock_svc.provider_mode == "mock"
        assert isinstance(mock_svc.provider, FakeLLMProvider)

        # 2. Gemini mode with key
        gemini_svc = AIService(
            override_settings=Settings(llm_provider="gemini", api_key="dummy_api_key_test")
        )
        assert gemini_svc.provider_mode == "gemini"
        assert isinstance(gemini_svc.provider, GeminiProvider)
