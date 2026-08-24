"""Unit tests for GeminiProvider.

All tests mock the httpx.Client.post boundary so no real API key or
network connection is required.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from engineering_graphics_ai.models.gemini import (
    ConfigurationError,
    GeminiProvider,
    LLMProviderError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_gemini_response(text: str) -> MagicMock:
    """Build a mock httpx.Response that looks like a successful Gemini reply."""
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": text}],
                }
            }
        ]
    }
    response.raise_for_status.return_value = None
    return response


def _patched_post(return_value):
    """Return a context-manager patch for httpx.Client.post."""
    return patch("httpx.Client.post", return_value=return_value)


# ---------------------------------------------------------------------------
# Happy-path
# ---------------------------------------------------------------------------

def test_generate_returns_extracted_text() -> None:
    """Provider returns the text from the first candidate part."""
    expected = "To divide a line into equal parts, draw an auxiliary line."
    mock_resp = _make_gemini_response(expected)

    with _patched_post(mock_resp):
        provider = GeminiProvider(api_key="fake-key-for-test")
        result = provider.generate("How do I divide a line into equal parts?")

    assert result == expected


def test_generate_concatenates_multiple_parts() -> None:
    """When Gemini returns multiple parts, their texts are joined."""
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Part one. "}, {"text": "Part two."}],
                }
            }
        ]
    }
    response.raise_for_status.return_value = None

    with patch("httpx.Client.post", return_value=response):
        provider = GeminiProvider(api_key="fake-key-for-test")
        result = provider.generate("Question")

    assert result == "Part one. Part two."


def test_provider_does_not_add_grounding_knowledge() -> None:
    """The prompt is forwarded verbatim; no EG facts are injected by the provider."""
    sentinel_prompt = "SENTINEL_PROMPT_TEXT"
    captured: list[dict] = []

    def capturing_post(url, *, params, json, **kwargs):  # noqa: ANN001, ANN201
        captured.append({"url": url, "params": params, "json": json})
        return _make_gemini_response("ok")

    with patch("httpx.Client.post", side_effect=capturing_post):
        provider = GeminiProvider(api_key="fake-key-for-test")
        provider.generate(sentinel_prompt)

    assert len(captured) == 1
    sent_parts = captured[0]["json"]["contents"][0]["parts"]
    assert sent_parts == [{"text": sentinel_prompt}]


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_key", ["", "   ", None])
def test_missing_api_key_raises_configuration_error(bad_key) -> None:
    """Empty, whitespace-only, or None API key raises ConfigurationError at construction."""
    with pytest.raises(ConfigurationError, match="EGAI_API_KEY"):
        GeminiProvider(api_key=bad_key)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# HTTP / network errors
# ---------------------------------------------------------------------------

def test_http_error_raises_llm_provider_error() -> None:
    """Non-2xx responses are surfaced as LLMProviderError."""
    import httpx

    error_response = MagicMock()
    error_response.status_code = 429
    error_response.text = "Resource exhausted"

    http_error = httpx.HTTPStatusError(
        "429 Too Many Requests",
        request=MagicMock(),
        response=error_response,
    )

    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = http_error

    with patch("httpx.Client.post", return_value=mock_resp):
        provider = GeminiProvider(api_key="fake-key-for-test")
        with pytest.raises(LLMProviderError, match="HTTP 429"):
            provider.generate("Any question")


def test_request_error_raises_llm_provider_error() -> None:
    """Network-level errors (e.g. no connection) are surfaced as LLMProviderError."""
    import httpx

    with patch(
        "httpx.Client.post",
        side_effect=httpx.ConnectError("connection refused"),
    ):
        provider = GeminiProvider(api_key="fake-key-for-test")
        with pytest.raises(LLMProviderError, match="HTTP request to Gemini failed"):
            provider.generate("Any question")


# ---------------------------------------------------------------------------
# Malformed response
# ---------------------------------------------------------------------------

def test_malformed_response_missing_candidates_raises_llm_provider_error() -> None:
    """Response without 'candidates' key raises LLMProviderError."""
    bad_response = MagicMock()
    bad_response.raise_for_status.return_value = None
    bad_response.json.return_value = {"error": "something went wrong"}

    with patch("httpx.Client.post", return_value=bad_response):
        provider = GeminiProvider(api_key="fake-key-for-test")
        with pytest.raises(LLMProviderError, match="Unexpected Gemini response"):
            provider.generate("Any question")


def test_empty_candidates_list_raises_llm_provider_error() -> None:
    """Empty candidates list raises LLMProviderError with a clear message."""
    empty_response = MagicMock()
    empty_response.raise_for_status.return_value = None
    empty_response.json.return_value = {"candidates": []}

    with patch("httpx.Client.post", return_value=empty_response):
        provider = GeminiProvider(api_key="fake-key-for-test")
        with pytest.raises(LLMProviderError, match="empty candidates"):
            provider.generate("Any question")


# ---------------------------------------------------------------------------
# Security: API key must not appear in repr
# ---------------------------------------------------------------------------

def test_api_key_is_not_exposed_in_repr() -> None:
    """repr(provider) must not contain the API key."""
    secret = "super-secret-api-key-12345"
    provider = GeminiProvider(api_key=secret, model="gemini-2.0-flash")
    assert secret not in repr(provider)
    assert "GeminiProvider" in repr(provider)
    assert "gemini-2.0-flash" in repr(provider)


# ---------------------------------------------------------------------------
# Model default
# ---------------------------------------------------------------------------

def test_default_model_is_gemini_flash() -> None:
    """When no model is supplied, the provider defaults to gemini-3.6-flash."""
    provider = GeminiProvider(api_key="fake-key-for-test")
    assert provider.model == "gemini-3.6-flash"


def test_custom_model_is_stored() -> None:
    """A custom model name is stored on the provider."""
    provider = GeminiProvider(api_key="fake-key-for-test", model="gemini-1.5-pro")
    assert provider.model == "gemini-1.5-pro"


# ---------------------------------------------------------------------------
# Retry behaviour — new tests (Batch 1)
# ---------------------------------------------------------------------------

def _make_http_status_error(status_code: int, text: str = "") -> "httpx.HTTPStatusError":
    """Build a fake HTTPStatusError for the given status code."""
    import httpx
    error_response = MagicMock()
    error_response.status_code = status_code
    error_response.text = text
    return httpx.HTTPStatusError(
        f"HTTP {status_code}",
        request=MagicMock(),
        response=error_response,
    )


def _fail_then_succeed(status_code: int, success_text: str):
    """Return a (fail_response, success_response) pair for side_effect lists."""
    fail_resp = MagicMock()
    fail_resp.raise_for_status.side_effect = _make_http_status_error(status_code)
    return fail_resp, _make_gemini_response(success_text)


def test_retries_on_429_and_eventually_succeeds() -> None:
    """A single 429 is retried and the successful second attempt is returned."""
    fail_resp, success_resp = _fail_then_succeed(429, "Answer after rate-limit retry")

    with _patched_post(None) as mock_post:
        mock_post.side_effect = [fail_resp, success_resp]
        with patch("time.sleep"):
            provider = GeminiProvider(api_key="fake-key-for-test")
            result = provider.generate("Question")

    assert result == "Answer after rate-limit retry"
    assert mock_post.call_count == 2


def test_retries_on_500_and_eventually_succeeds() -> None:
    """A single 500 server error is retried and the successful second attempt is used."""
    fail_resp, success_resp = _fail_then_succeed(500, "Answer after 500 retry")

    with _patched_post(None) as mock_post:
        mock_post.side_effect = [fail_resp, success_resp]
        with patch("time.sleep"):
            provider = GeminiProvider(api_key="fake-key-for-test")
            result = provider.generate("Question")

    assert result == "Answer after 500 retry"
    assert mock_post.call_count == 2


@pytest.mark.parametrize("retryable_code", [429, 500, 502, 503, 504])
def test_all_retryable_codes_trigger_a_retry(retryable_code: int) -> None:
    """HTTP 429, 500, 502, 503, and 504 are all retried."""
    fail_resp, success_resp = _fail_then_succeed(retryable_code, "Recovered")

    with _patched_post(None) as mock_post:
        mock_post.side_effect = [fail_resp, success_resp]
        with patch("time.sleep"):
            provider = GeminiProvider(api_key="fake-key-for-test")
            result = provider.generate("Question")

    assert result == "Recovered"


@pytest.mark.parametrize("non_retryable_code", [400, 401, 403, 404])
def test_non_retryable_4xx_raises_immediately_without_retry(non_retryable_code: int) -> None:
    """4xx errors other than 429 are not retried — the error is raised on the first attempt."""
    fail_resp = MagicMock()
    fail_resp.raise_for_status.side_effect = _make_http_status_error(non_retryable_code)

    with _patched_post(None) as mock_post:
        mock_post.side_effect = [fail_resp]
        provider = GeminiProvider(api_key="fake-key-for-test")
        with pytest.raises(LLMProviderError, match=f"HTTP {non_retryable_code}"):
            provider.generate("Question")

    # Only called once — no retry.
    assert mock_post.call_count == 1


def test_all_attempts_exhausted_raises_llm_provider_error() -> None:
    """When all 3 attempts fail with a retryable error, LLMProviderError is raised."""
    fail_resp = MagicMock()
    fail_resp.raise_for_status.side_effect = _make_http_status_error(429, "Rate limited")

    # Three consecutive failures.
    with _patched_post(None) as mock_post:
        mock_post.side_effect = [fail_resp, fail_resp, fail_resp]
        with patch("time.sleep"):
            provider = GeminiProvider(api_key="fake-key-for-test")
            with pytest.raises(LLMProviderError, match="all 3 attempts"):
                provider.generate("Question")

    assert mock_post.call_count == 3


def test_exponential_backoff_sleep_is_called_between_retries() -> None:
    """time.sleep is called with increasing delays (1 s, 2 s) between retry attempts."""
    fail_resp = MagicMock()
    fail_resp.raise_for_status.side_effect = _make_http_status_error(429)
    success_resp = _make_gemini_response("ok")

    with _patched_post(None) as mock_post:
        mock_post.side_effect = [fail_resp, fail_resp, success_resp]
        with patch("time.sleep") as mock_sleep:
            provider = GeminiProvider(api_key="fake-key-for-test")
            provider.generate("Question")

    # Two sleeps: 2^0=1 after first failure, 2^1=2 after second failure.
    assert mock_sleep.call_count == 2
    calls = [c.args[0] for c in mock_sleep.call_args_list]
    assert calls == [1, 2]


def test_network_error_is_not_retried() -> None:
    """Connection errors are not retryable and raise LLMProviderError immediately."""
    import httpx

    with _patched_post(None) as mock_post:
        mock_post.side_effect = httpx.ConnectError("connection refused")
        provider = GeminiProvider(api_key="fake-key-for-test")
        with pytest.raises(LLMProviderError, match="HTTP request to Gemini failed"):
            provider.generate("Question")

    # Never retried — called exactly once.
    assert mock_post.call_count == 1
