"""HTTP client for the Ollama health check and streaming chat endpoint."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from typing import Any

import requests

logger = logging.getLogger(__name__)

_MAX_ERROR_DETAIL_CHARS = 300
_NO_ERROR_DETAIL = "No error details were returned."


class OllamaError(Exception):
    """Base class for expected Ollama failures with user-safe messages."""


class OllamaUnavailableError(OllamaError):
    """Raised when the Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaUnavailableError):
    """Raised when Ollama does not respond within the configured timeout."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when Ollama reports that the selected model is missing."""


class OllamaAPIError(OllamaError):
    """Raised when Ollama rejects a request with an HTTP error."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class OllamaStreamError(OllamaError):
    """Raised when a streaming response is malformed or interrupted."""


class OllamaClient:
    """Small client for the two Ollama endpoints used by the application."""

    def __init__(
        self,
        *,
        base_url: str,
        health_timeout_seconds: float,
        chat_timeout_seconds: float,
        http_client: Any = requests,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._health_timeout_seconds = health_timeout_seconds
        self._chat_timeout_seconds = chat_timeout_seconds
        self._http = http_client

    def is_healthy(self) -> bool:
        """Return ``True`` only when Ollama's root endpoint answers HTTP 200."""

        try:
            response = self._http.get(
                f"{self._base_url}/",
                timeout=self._health_timeout_seconds,
            )
            return response.status_code == 200
        except requests.exceptions.RequestException as exc:
            logger.debug("Ollama health check failed: %s", exc)
            return False

    def stream_chat(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, str]],
        temperature: float,
    ) -> Iterator[str]:
        """Yield text chunks from Ollama's streaming ``/api/chat`` endpoint.

        Expected failures are converted into ``OllamaError`` subclasses with
        short, actionable messages. Unexpected programming errors are left to
        propagate to the caller.
        """

        payload = {
            "model": model,
            "messages": list(messages),
            "stream": True,
            "options": {"temperature": temperature},
        }
        response_started = False

        try:
            with self._http.post(
                f"{self._base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=self._chat_timeout_seconds,
            ) as response:
                response_started = True

                try:
                    response.raise_for_status()
                except requests.exceptions.HTTPError as exc:
                    raise self._http_error(response, model=model) from exc

                finished = False
                for line in response.iter_lines():
                    if not line or not line.strip():
                        continue

                    chunk = _parse_stream_line(line)
                    error_detail = chunk.get("error")
                    if isinstance(error_detail, str) and error_detail.strip():
                        raise OllamaStreamError(
                            "Ollama reported an error while generating the "
                            f"response: {_shorten(error_detail)}"
                        )

                    message = chunk.get("message")
                    if isinstance(message, dict):
                        content = message.get("content")
                        if isinstance(content, str) and content:
                            yield content

                    if chunk.get("done") is True:
                        finished = True
                        break

                if not finished:
                    raise OllamaStreamError(
                        "The response from Ollama ended before it was complete. "
                        "Try again."
                    )

        except OllamaError:
            raise
        except requests.exceptions.Timeout as exc:
            raise OllamaTimeoutError(
                f"Ollama did not respond within {self._chat_timeout_seconds:g} "
                "seconds. The model may still be loading, or the request may be "
                "too large. Wait a moment and try again."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            if response_started:
                raise OllamaStreamError(
                    "The connection to Ollama was interrupted before the "
                    "response finished. Make sure Ollama is still running, "
                    "then try again."
                ) from exc
            raise OllamaUnavailableError(self._unavailable_message()) from exc
        except requests.exceptions.RequestException as exc:
            if response_started:
                raise OllamaStreamError(
                    "The connection to Ollama was interrupted before the "
                    "response finished. Make sure Ollama is still running, "
                    "then try again."
                ) from exc
            raise OllamaUnavailableError(self._unavailable_message()) from exc

    def _unavailable_message(self) -> str:
        return (
            f"Could not connect to Ollama at {self._base_url}. Make sure Ollama "
            "is running (run `ollama serve` in a terminal) and that "
            "OLLAMA_BASE_URL is correct."
        )

    def _http_error(self, response: Any, *, model: str) -> OllamaError:
        status_code = int(response.status_code)
        detail = _response_detail(response)
        detail_sentence = (
            detail if detail.endswith((".", "!", "?")) else f"{detail}."
        )

        if status_code == 404:
            return OllamaModelNotFoundError(
                f"The model `{model}` is not available in Ollama. Run "
                f"`ollama pull {model}` in a terminal, then try again."
            )
        if status_code == 400:
            return OllamaAPIError(
                f"Ollama rejected the request (HTTP 400): {detail_sentence} "
                "Try a shorter message or clear the chat.",
                status_code=status_code,
            )
        if status_code in {401, 403}:
            return OllamaAPIError(
                f"Ollama refused the request (HTTP {status_code}): "
                f"{detail_sentence} Check the Ollama server configuration.",
                status_code=status_code,
            )
        if status_code >= 500:
            return OllamaAPIError(
                f"Ollama reported a server error (HTTP {status_code}): "
                f"{detail_sentence} Check the Ollama logs and try again.",
                status_code=status_code,
            )
        return OllamaAPIError(
            f"Ollama returned an error (HTTP {status_code}): {detail}",
            status_code=status_code,
        )


def _parse_stream_line(line: bytes | str) -> dict[str, Any]:
    if isinstance(line, bytes):
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OllamaStreamError(
                "Ollama sent a response that was not valid UTF-8. Check the "
                "Ollama server logs and try again."
            ) from exc
    else:
        text = line

    try:
        chunk = json.loads(text)
    except json.JSONDecodeError as exc:
        raise OllamaStreamError(
            "Ollama sent an unreadable streaming response. Check the Ollama "
            "server logs and try again."
        ) from exc

    if not isinstance(chunk, dict):
        raise OllamaStreamError(
            "Ollama sent an unexpected streaming response. Check the Ollama "
            "server logs and try again."
        )
    return chunk


def _response_detail(response: Any) -> str:
    """Extract a short error message from an Ollama HTTP error response."""

    try:
        body = response.json()
    except ValueError:
        body = None

    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, str) and error.strip():
            return _shorten(error)

    text = response.text
    if isinstance(text, str) and text.strip():
        return _shorten(text)
    return _NO_ERROR_DETAIL


def _shorten(text: str, max_chars: int = _MAX_ERROR_DETAIL_CHARS) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."
