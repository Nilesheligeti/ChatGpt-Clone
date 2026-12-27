"""Unit tests for the Ollama HTTP client using fake transports."""

from __future__ import annotations

import json

import pytest
import requests

from chatbot.ollama import (
    OllamaAPIError,
    OllamaClient,
    OllamaModelNotFoundError,
    OllamaStreamError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from tests.fakes import FakeHttp, FakeResponse, content_line, streaming_lines

BASE_URL = "http://ollama.test:11434"
MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hello"},
]


def make_client(
    http: FakeHttp,
    *,
    health_timeout: float = 1.5,
    chat_timeout: float = 30.0,
) -> OllamaClient:
    return OllamaClient(
        base_url=BASE_URL + "/",
        health_timeout_seconds=health_timeout,
        chat_timeout_seconds=chat_timeout,
        http_client=http,
    )


def collect_chunks(client: OllamaClient) -> list[str]:
    return list(
        client.stream_chat(
            model="qwen2.5:3b",
            messages=MESSAGES,
            temperature=0.7,
        )
    )


class TestHealthCheck:
    def test_returns_true_for_http_200_and_uses_root_endpoint(self) -> None:
        http = FakeHttp(get_response=FakeResponse(status_code=200))
        assert make_client(http).is_healthy() is True
        assert http.get_calls == [{"url": BASE_URL + "/", "timeout": 1.5}]

    @pytest.mark.parametrize("status_code", [204, 301, 404, 500])
    def test_returns_false_for_non_200_status(self, status_code: int) -> None:
        http = FakeHttp(get_response=FakeResponse(status_code=status_code))
        assert make_client(http).is_healthy() is False

    @pytest.mark.parametrize(
        "error",
        [
            requests.exceptions.ConnectionError("refused"),
            requests.exceptions.Timeout("timed out"),
            requests.exceptions.RequestException("other"),
        ],
    )
    def test_returns_false_for_request_failures(self, error: Exception) -> None:
        http = FakeHttp(get_error=error)
        assert make_client(http).is_healthy() is False


class TestStreamChatRequest:
    def test_posts_exact_payload_and_returns_streamed_text(self) -> None:
        response = FakeResponse(lines=streaming_lines("Hello ", "world."))
        http = FakeHttp(post_responses=[response])

        chunks = collect_chunks(make_client(http, chat_timeout=45.0))

        assert chunks == ["Hello ", "world."]
        assert http.post_calls == [
            {
                "url": BASE_URL + "/api/chat",
                "json": {
                    "model": "qwen2.5:3b",
                    "messages": MESSAGES,
                    "stream": True,
                    "options": {"temperature": 0.7},
                },
                "stream": True,
                "timeout": 45.0,
            }
        ]
        assert response.entered is True
        assert response.exited is True

    def test_accepts_tuple_of_messages_and_copies_it_into_payload(self) -> None:
        response = FakeResponse(lines=streaming_lines("ok"))
        http = FakeHttp(post_responses=[response])
        messages = ({"role": "user", "content": "Hi"},)

        list(
            make_client(http).stream_chat(
                model="mistral",
                messages=messages,  # type: ignore[arg-type]
                temperature=0.0,
            )
        )

        payload = http.post_calls[0]["json"]
        assert payload["messages"] == [{"role": "user", "content": "Hi"}]
        assert isinstance(payload["messages"], list)
        assert payload["model"] == "mistral"
        assert payload["options"] == {"temperature": 0.0}

    def test_ignores_empty_unknown_and_non_text_content(self) -> None:
        lines = [
            b"",
            json.dumps({"message": {"role": "assistant", "content": ""}}).encode(),
            json.dumps({"message": {"role": "assistant", "content": 123}}).encode(),
            json.dumps({"message": "not a dict"}).encode(),
            json.dumps({"done": False}).encode(),
            content_line("kept"),
            b"   ",
            content_line("", done=True),
        ]
        http = FakeHttp(post_responses=[FakeResponse(lines=lines)])

        chunks = collect_chunks(make_client(http))

        assert chunks == ["kept"]

    def test_done_chunk_may_contain_final_content(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(
                    lines=[
                        content_line("Hello "),
                        content_line("world.", done=True),
                    ]
                )
            ]
        )

        assert collect_chunks(make_client(http)) == ["Hello ", "world."]

    def test_stops_reading_after_done_chunk(self) -> None:
        lines = [
            content_line("First"),
            content_line("", done=True),
            b"this is not json and must not be parsed",
            content_line("IGNORED"),
        ]
        http = FakeHttp(post_responses=[FakeResponse(lines=lines)])

        assert collect_chunks(make_client(http)) == ["First"]

    def test_done_only_stream_returns_no_chunks(self) -> None:
        http = FakeHttp(
            post_responses=[FakeResponse(lines=streaming_lines())]
        )
        assert collect_chunks(make_client(http)) == []


class TestStreamProtocolErrors:
    def test_stream_ending_without_done_raises_after_partial_chunks(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(lines=[content_line("Partial"), content_line(" more")])
            ]
        )
        chunks: list[str] = []

        with pytest.raises(OllamaStreamError, match="ended before it was complete"):
            for chunk in make_client(http).stream_chat(
                model="qwen2.5:3b",
                messages=MESSAGES,
                temperature=0.7,
            ):
                chunks.append(chunk)

        assert chunks == ["Partial", " more"]

    def test_malformed_json_line_raises_after_earlier_chunks(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(
                    lines=[content_line("Partial"), b"{not valid json", content_line("", done=True)]
                )
            ]
        )
        chunks: list[str] = []

        with pytest.raises(OllamaStreamError, match="unreadable streaming response"):
            for chunk in make_client(http).stream_chat(
                model="qwen2.5:3b",
                messages=MESSAGES,
                temperature=0.7,
            ):
                chunks.append(chunk)

        assert chunks == ["Partial"]

    def test_invalid_utf8_line_raises_stream_error(self) -> None:
        http = FakeHttp(post_responses=[FakeResponse(lines=[b"\xff\xfe"])])

        with pytest.raises(OllamaStreamError, match="not valid UTF-8"):
            collect_chunks(make_client(http))

    @pytest.mark.parametrize("line", [b"[]", b"123", b'"text"', b"null"])
    def test_non_object_json_line_raises_stream_error(self, line: bytes) -> None:
        http = FakeHttp(post_responses=[FakeResponse(lines=[line])])

        with pytest.raises(OllamaStreamError, match="unexpected streaming response"):
            collect_chunks(make_client(http))

    def test_error_object_inside_stream_raises_with_detail(self) -> None:
        error_line = json.dumps(
            {"error": "  model runner\ncrashed unexpectedly  "}
        ).encode()
        http = FakeHttp(post_responses=[FakeResponse(lines=[error_line])])

        with pytest.raises(OllamaStreamError) as exc_info:
            collect_chunks(make_client(http))

        assert str(exc_info.value) == (
            "Ollama reported an error while generating the response: "
            "model runner crashed unexpectedly"
        )


class TestHttpErrors:
    def test_404_raises_model_not_found_with_pull_instruction(self) -> None:
        response = FakeResponse(
            status_code=404,
            json_body={"error": "model 'qwen2.5:3b' not found"},
            text='{"error":"model not found"}',
        )
        http = FakeHttp(post_responses=[response])

        with pytest.raises(OllamaModelNotFoundError) as exc_info:
            collect_chunks(make_client(http))

        message = str(exc_info.value)
        assert "`qwen2.5:3b` is not available in Ollama" in message
        assert "`ollama pull qwen2.5:3b`" in message
        assert response.exited is True

    def test_400_includes_json_detail_and_shortening_hint(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(
                    status_code=400,
                    json_body={"error": "input length exceeds the context length"},
                )
            ]
        )

        with pytest.raises(OllamaAPIError) as exc_info:
            collect_chunks(make_client(http))

        error = exc_info.value
        assert error.status_code == 400
        assert "HTTP 400" in str(error)
        assert "input length exceeds the context length. " in str(error)
        assert "shorter message or clear the chat" in str(error)

    @pytest.mark.parametrize("status_code", [401, 403])
    def test_auth_errors_are_reported_as_refused(self, status_code: int) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(status_code=status_code, json_body={"error": "denied"})
            ]
        )

        with pytest.raises(OllamaAPIError) as exc_info:
            collect_chunks(make_client(http))

        assert exc_info.value.status_code == status_code
        assert f"refused the request (HTTP {status_code})" in str(exc_info.value)
        assert "denied. Check the Ollama server configuration." in str(exc_info.value)

    @pytest.mark.parametrize("status_code", [500, 503])
    def test_server_errors_include_detail(self, status_code: int) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(status_code=status_code, json_body={"error": "boom"})
            ]
        )

        with pytest.raises(OllamaAPIError) as exc_info:
            collect_chunks(make_client(http))

        assert exc_info.value.status_code == status_code
        assert f"server error (HTTP {status_code})" in str(exc_info.value)
        assert "boom. Check the Ollama logs and try again." in str(exc_info.value)

    def test_other_status_uses_generic_message_and_falls_back_to_text(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(
                    status_code=418,
                    json_error=True,
                    text="  teapot\noverload  ",
                )
            ]
        )

        with pytest.raises(OllamaAPIError) as exc_info:
            collect_chunks(make_client(http))

        assert str(exc_info.value) == "Ollama returned an error (HTTP 418): teapot overload"

    def test_other_status_with_empty_body_uses_default_detail(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(status_code=418, json_error=True, text="   ")
            ]
        )

        with pytest.raises(OllamaAPIError, match="No error details were returned"):
            collect_chunks(make_client(http))

    def test_long_error_detail_is_shortened(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(status_code=418, json_body={"error": "x" * 1000})
            ]
        )

        with pytest.raises(OllamaAPIError) as exc_info:
            collect_chunks(make_client(http))

        message = str(exc_info.value)
        assert "x" * 301 not in message
        assert "..." in message


class TestTransportFailures:
    def test_connection_error_before_response_is_unavailable(self) -> None:
        http = FakeHttp(
            post_responses=[requests.exceptions.ConnectionError("refused")]
        )

        with pytest.raises(OllamaUnavailableError) as exc_info:
            collect_chunks(make_client(http))

        message = str(exc_info.value)
        assert f"Could not connect to Ollama at {BASE_URL}" in message
        assert "OLLAMA_BASE_URL" in message

    def test_timeout_before_response_is_timeout_error(self) -> None:
        http = FakeHttp(post_responses=[requests.exceptions.Timeout("slow")])

        with pytest.raises(OllamaTimeoutError) as exc_info:
            collect_chunks(make_client(http, chat_timeout=12.5))

        message = str(exc_info.value)
        assert "did not respond within 12.5 seconds" in message
        assert "model may still be loading" in message

    def test_generic_request_exception_before_response_is_unavailable(self) -> None:
        http = FakeHttp(
            post_responses=[requests.exceptions.RequestException("other problem")]
        )

        with pytest.raises(OllamaUnavailableError, match="Could not connect to Ollama"):
            collect_chunks(make_client(http))

    def test_connection_loss_while_reading_stream_is_interrupted_error(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(
                    lines=[
                        content_line("Partial"),
                        requests.exceptions.ConnectionError("connection reset"),
                    ]
                )
            ]
        )
        chunks: list[str] = []

        with pytest.raises(OllamaStreamError, match="connection to Ollama was interrupted"):
            for chunk in make_client(http).stream_chat(
                model="qwen2.5:3b",
                messages=MESSAGES,
                temperature=0.7,
            ):
                chunks.append(chunk)

        assert chunks == ["Partial"]

    def test_chunked_encoding_failure_while_reading_is_stream_error(self) -> None:
        http = FakeHttp(
            post_responses=[
                FakeResponse(
                    lines=[requests.exceptions.ChunkedEncodingError("bad chunk")]
                )
            ]
        )

        with pytest.raises(OllamaStreamError, match="connection to Ollama was interrupted"):
            collect_chunks(make_client(http))

    def test_timeout_while_reading_stream_is_timeout_error(self) -> None:
        http = FakeHttp(
            post_responses=[FakeResponse(lines=[requests.exceptions.ReadTimeout("slow")])]
        )

        with pytest.raises(OllamaTimeoutError, match="did not respond"):
            collect_chunks(make_client(http))
