"""Google Gemini REST provider implementing the LLMProvider protocol.

Uses httpx (already in the project venv) to call the Gemini Developer API.
No vendor SDK is required.  The API key is never logged or repr-ed.

Environment variables (set via .env or shell):
    EGAI_LLM_PROVIDER=gemini
    EGAI_LLM_MODEL=gemini-2.0-flash      # optional — this is the default
    EGAI_LLM_TIMEOUT=60                  # optional — seconds, default 60
    EGAI_API_KEY=<your-gemini-api-key>
"""

from __future__ import annotations

import time

__all__ = ["ConfigurationError", "LLMProviderError", "GeminiProvider"]

_GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

DEFAULT_MODEL = "gemini-3.6-flash"

# HTTP status codes that are safe to retry (transient server-side errors).
# 4xx errors other than 429 indicate client problems that won't be resolved by retrying.
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

# Total number of attempts (1 initial + N-1 retries).
_MAX_ATTEMPTS = 3


class ConfigurationError(ValueError):
    """Raised when a required provider credential or setting is missing."""


class LLMProviderError(RuntimeError):
    """Raised when the Gemini REST call fails or returns an unexpected response."""


class GeminiProvider:
    """LLMProvider implementation that calls the Gemini Developer REST API.

    The provider satisfies the ``LLMProvider`` Protocol::

        def generate(self, prompt: str) -> str: ...

    The full RAG prompt produced by the existing prompt builder is sent
    verbatim as a single user turn.  No Engineering Graphics knowledge is
    added or modified inside this class.

    Retry behaviour
    ---------------
    Transient HTTP errors (429 Too Many Requests, 500/502/503/504) are retried
    up to ``_MAX_ATTEMPTS`` times total with exponential back-off (1 s, 2 s, …).
    Non-retryable 4xx errors are raised immediately without retrying.
    Network-level errors (DNS failure, connection refused) are raised immediately.
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
    ) -> None:
        """Construct a GeminiProvider.

        Args:
            api_key:  Gemini Developer API key (``EGAI_API_KEY``).  Must be
                      a non-empty string; a ``ConfigurationError`` is raised
                      otherwise.  Never stored in repr or logs.
            model:    Gemini model name (``EGAI_LLM_MODEL``).
                      Defaults to ``gemini-2.0-flash``.
            timeout:  HTTP request timeout in seconds (``EGAI_LLM_TIMEOUT``).
                      Defaults to 60 s.

        Raises:
            ConfigurationError: When *api_key* is empty or None.
        """
        if not api_key or not api_key.strip():
            raise ConfigurationError(
                "EGAI_API_KEY must be set to a valid Gemini API key when using "
                "the 'gemini' provider.  Obtain a free key at "
                "https://aistudio.google.com/app/apikey"
            )
        self._api_key = api_key          # never exposed in repr or logs
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout

    # ------------------------------------------------------------------
    # LLMProvider protocol
    # ------------------------------------------------------------------

    def generate(self, prompt: str) -> str:
        """Send *prompt* to Gemini and return the generated text."""
        return self._post_parts([{"text": prompt}])

    def generate_multimodal(
        self,
        prompt: str,
        images: list[tuple[bytes, str]],
    ) -> str:
        """Send *prompt* together with original image bytes (inline base64) to Gemini."""
        import base64

        parts: list[dict] = [{"text": prompt}]
        for img_bytes, mime_type in images:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(img_bytes).decode("ascii"),
                    }
                }
            )
        return self._post_parts(parts)

    def _post_parts(self, parts: list[dict]) -> str:
        """Internal REST poster with bounded retries and explicit timeout."""
        import httpx  # local import — keeps the module importable without httpx installed

        url = _GEMINI_ENDPOINT.format(model=self.model)
        payload = {"contents": [{"role": "user", "parts": parts}]}
        last_exc: Exception | None = None

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(_MAX_ATTEMPTS):
                try:
                    response = client.post(
                        url,
                        params={"key": self._api_key},
                        json=payload,
                    )
                    response.raise_for_status()
                    return self._extract_text(response.json())

                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    body_low = exc.response.text[:400].lower()
                    # Do NOT waste retries on permanent auth/client errors or exhausted daily quotas
                    is_daily_quota = status == 429 and ("perday" in body_low or "daily" in body_low or "quota exceeded" in body_low)
                    if status not in _RETRYABLE_STATUS_CODES or is_daily_quota:
                        raise LLMProviderError(
                            f"Gemini API returned HTTP {status}: "
                            f"{exc.response.text[:200]}"
                        ) from exc

                    last_exc = exc
                    if attempt < _MAX_ATTEMPTS - 1:
                        retry_after = exc.response.headers.get("Retry-After")
                        wait = min(float(retry_after), 8.0) if (isinstance(retry_after, str) and retry_after.isdigit()) else (2 ** attempt)
                        time.sleep(wait)

                except httpx.RequestError as exc:
                    # Network-level failure — do not retry, raise immediately.
                    raise LLMProviderError(
                        f"HTTP request to Gemini failed: {exc}"
                    ) from exc

        # All attempts exhausted on retryable errors.
        assert last_exc is not None  # always set inside the loop above
        status = last_exc.response.status_code  # type: ignore[attr-defined]
        raise LLMProviderError(
            f"Gemini API returned HTTP {status} on all {_MAX_ATTEMPTS} attempts: "
            f"{last_exc.response.text[:200]}"  # type: ignore[attr-defined]
        ) from last_exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(data: dict) -> str:
        """Extract the first candidate's text from a Gemini JSON response.

        Raises:
            LLMProviderError: When the response is missing expected fields.
        """
        try:
            candidates = data["candidates"]
            if not candidates:
                raise LLMProviderError(
                    "Gemini returned an empty candidates list.  "
                    "The model may have blocked the request."
                )
            parts = candidates[0]["content"]["parts"]
            return "".join(part["text"] for part in parts if "text" in part)
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                f"Unexpected Gemini response structure: {exc!r}.  "
                f"Raw response keys: {list(data.keys()) if isinstance(data, dict) else type(data)}"
            ) from exc

    # ------------------------------------------------------------------
    # Safety: do not expose the API key in repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"GeminiProvider(model={self.model!r})"
