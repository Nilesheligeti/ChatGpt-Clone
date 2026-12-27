"""Test doubles used by the automated test suite."""

from __future__ import annotations

import json
from typing import Any

import requests


class FakeResponse:
    """Minimal requests.Response double for HTTP and streaming tests."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        lines: list[bytes | str | BaseException] | None = None,
        json_body: Any = None,
        json_error: bool = False,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._lines = list(lines or [])
        self._json_body = json_body
        self._json_error = json_error
        self.text = text
        self.entered = False
        self.exited = False

    def json(self) -> Any:
        if self._json_error:
            raise ValueError("Response body is not JSON")
        return self._json_body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(
                f"{self.status_code} Client Error",
                response=self,
            )

    def iter_lines(self):
        for line in self._lines:
            if isinstance(line, BaseException):
                raise line
            yield line

    def __enter__(self) -> FakeResponse:
        self.entered = True
        return self

    def __exit__(self, *args: object) -> bool:
        self.exited = True
        return False


class FakeHttp:
    """Records requests and returns queued responses."""

    def __init__(
        self,
        *,
        get_response: FakeResponse | None = None,
        get_error: BaseException | None = None,
        post_responses: list[Any] | None = None,
    ) -> None:
        self._get_response = get_response or FakeResponse(status_code=200)
        self._get_error = get_error
        self._post_responses = list(post_responses or [])
        self.get_calls: list[dict[str, Any]] = []
        self.post_calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.get_calls.append({"url": url, **kwargs})
        if self._get_error is not None:
            raise self._get_error
        return self._get_response

    def post(self, url: str, **kwargs: Any) -> Any:
        self.post_calls.append({"url": url, **kwargs})
        if not self._post_responses:
            raise AssertionError("Unexpected POST request in test")
        response = self._post_responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def content_line(content: str, *, done: bool = False) -> bytes:
    """Build one newline-delimited Ollama stream chunk."""

    return json.dumps(
        {
            "model": "qwen2.5:3b",
            "message": {"role": "assistant", "content": content},
            "done": done,
        }
    ).encode("utf-8")


def streaming_lines(*chunks: str, done_chunk: bool = True) -> list[bytes]:
    """Build content chunks followed by a final ``done: true`` chunk."""

    lines = [content_line(chunk) for chunk in chunks]
    if done_chunk:
        lines.append(content_line("", done=True))
    return lines
