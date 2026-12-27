"""Streamlit AppTest coverage for the recreated user interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest
from streamlit.testing.v1 import AppTest

from chatbot.config import DEFAULT_MODEL_OPTIONS, DEFAULT_SYSTEM_PROMPT
from chatbot.ollama import (
    OllamaClient,
    OllamaModelNotFoundError,
    OllamaStreamError,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
CONFIG_ENV_VARS = (
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_MODELS",
    "OLLAMA_HEALTH_TIMEOUT_SECONDS",
    "OLLAMA_CHAT_TIMEOUT_SECONDS",
    "MAX_PROMPT_CHARS",
    "MAX_CONTEXT_CHARS",
)
WELCOME_MESSAGE = "Hello! I'm your AI chatbot. How can I help you today?"
SIDEBAR_FOOTER = ("Developed by Eligeti Nilesh", "GitHub: Nilesheligeti")


def _unexpected_stream(self, **kwargs: Any):
    raise AssertionError("stream_chat should not have been called")
    yield  # pragma: no cover - makes this a generator function


def _configure_environment(
    monkeypatch: pytest.MonkeyPatch,
    values: dict[str, str] | None = None,
) -> None:
    for name in CONFIG_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in (values or {}).items():
        monkeypatch.setenv(name, value)


def _start_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    healthy: bool = True,
    stream: Callable[..., Any] | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 25,
) -> AppTest:
    _configure_environment(monkeypatch, env)
    monkeypatch.setattr(OllamaClient, "is_healthy", lambda self: healthy)
    monkeypatch.setattr(
        OllamaClient,
        "stream_chat",
        stream if stream is not None else _unexpected_stream,
    )
    return AppTest.from_file(str(APP_PATH), default_timeout=timeout).run()


def _send_chat(app: AppTest, prompt: str, *, timeout: float | None = None) -> AppTest:
    app.chat_input[0].set_value(prompt)
    if timeout is None:
        return app.run()
    return app.run(timeout=timeout)


class TestInitialPage:
    def test_default_controls_and_branding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        app = _start_app(monkeypatch)

        assert list(app.exception) == []
        assert list(app.error) == []
        assert list(app.info) == []
        assert len(app.chat_input) == 1

        assert app.sidebar.title[0].value == "Chatbot Settings"

        model_select = app.sidebar.selectbox[0]
        assert model_select.label == "AI Model"
        assert model_select.value == "qwen2.5:3b"
        assert model_select.options == list(DEFAULT_MODEL_OPTIONS)
        assert model_select.index == 0

        temperature = app.sidebar.slider[0]
        assert temperature.label == "Temperature / Creativity"
        assert temperature.value == pytest.approx(0.7)
        assert temperature.min == 0.0
        assert temperature.max == 1.0
        assert temperature.step == 0.1
        assert temperature.help == "0 = focused/robotic, 1 = creative"

        system_prompt = app.sidebar.text_area[0]
        assert system_prompt.label == "System Prompt"
        assert system_prompt.value == DEFAULT_SYSTEM_PROMPT
        assert system_prompt.max_chars == 4000

        clear_button = app.sidebar.button[0]
        assert clear_button.label == "Clear Chat"
        assert clear_button.key == "clear_chat"

        chat_input = app.chat_input[0]
        assert chat_input.placeholder == "Type your message..."
        assert chat_input.max_chars == 4000

        sidebar_markdown = [item.value for item in app.sidebar.markdown]
        assert "### Teaching Notes" not in sidebar_markdown
        assert tuple(item.value for item in app.sidebar.caption) == SIDEBAR_FOOTER

        # Empty chat state shows a short welcome message.
        assert app.markdown[0].value == WELCOME_MESSAGE
        rendered_text = "\n".join(item.value for item in app.markdown)
        assert "AI School" not in rendered_text
        assert "Tutorial" not in rendered_text

    def test_offline_health_check_shows_guidance_and_hides_chat(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _start_app(monkeypatch, healthy=False)

        assert list(app.exception) == []
        assert len(app.error) == 1
        assert "Ollama is not running or not reachable at http://localhost:11434" in app.error[0].value
        assert "ollama serve" in app.error[0].value
        assert len(app.info) == 1
        assert app.info[0].value == "Then pull a model using: ollama pull qwen2.5:3b"
        assert len(app.chat_input) == 0
        assert app.sidebar.button[0].label == "Clear Chat"


class TestChatFlow:
    def test_successful_streaming_chat_stores_display_and_model_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []

        def fake_stream(self: Any, *, model: str, messages: list[dict[str, str]], temperature: float):
            calls.append(
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
            )
            yield "Hello "
            yield "from the test model."

        app = _start_app(monkeypatch, stream=fake_stream)
        app = _send_chat(app, "Hi there")

        assert list(app.exception) == []
        assert list(app.error) == []
        conversation = app.session_state["conversation"]
        assert [(m.role, m.content, m.is_error) for m in conversation.messages] == [
            ("user", "Hi there", False),
            ("assistant", "Hello from the test model.", False),
        ]
        assert len(conversation.turns) == 1
        assert conversation.turns[0].prompt == "Hi there"
        assert conversation.turns[0].reply == "Hello from the test model."
        assert calls == [
            {
                "model": "qwen2.5:3b",
                "messages": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "Hi there"},
                ],
                "temperature": 0.7,
            }
        ]
        markdown_values = [item.value for item in app.markdown]
        assert "Hi there" in markdown_values
        assert "Hello from the test model." in markdown_values
        assert WELCOME_MESSAGE not in markdown_values

    def test_multi_turn_uses_current_settings_and_full_successful_history(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []

        def fake_stream(self: Any, *, model: str, messages: list[dict[str, str]], temperature: float):
            calls.append(
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
            )
            yield "Reply one." if len(calls) == 1 else "Reply two."

        app = _start_app(monkeypatch, stream=fake_stream)
        app = _send_chat(app, "First question")

        app.sidebar.selectbox[0].set_value("mistral")
        app.sidebar.slider[0].set_value(0.2)
        app.sidebar.text_area[0].set_value("Be brief.")
        app = app.run()

        assert app.sidebar.selectbox[0].value == "mistral"
        assert app.sidebar.slider[0].value == pytest.approx(0.2)
        assert app.sidebar.text_area[0].value == "Be brief."

        app = _send_chat(app, "Second question")

        assert list(app.exception) == []
        assert len(calls) == 2
        assert calls[0]["messages"] == [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "First question"},
        ]
        assert calls[1] == {
            "model": "mistral",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "Reply one."},
                {"role": "user", "content": "Second question"},
            ],
            "temperature": 0.2,
        }

    def test_clear_chat_resets_history_but_keeps_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []

        def fake_stream(self: Any, **kwargs: Any):
            calls.append(kwargs)
            yield "A reply."

        app = _start_app(monkeypatch, stream=fake_stream)
        app = _send_chat(app, "Hello")
        app.sidebar.selectbox[0].set_value("gemma2")
        app.sidebar.slider[0].set_value(0.3)
        app.sidebar.text_area[0].set_value("Stay concise.")
        app = app.run()
        calls_before_clear = len(calls)

        app.sidebar.button[0].click()
        app = app.run()

        conversation = app.session_state["conversation"]
        assert list(app.exception) == []
        assert conversation.messages == []
        assert conversation.turns == []
        assert len(calls) == calls_before_clear
        assert app.sidebar.selectbox[0].value == "gemma2"
        assert app.sidebar.slider[0].value == pytest.approx(0.3)
        assert app.sidebar.text_area[0].value == "Stay concise."
        assert "A reply." not in [item.value for item in app.markdown]
        assert WELCOME_MESSAGE in [item.value for item in app.markdown]


class TestErrorAndEdgeCases:
    def test_error_is_visible_on_reruns_but_not_sent_to_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []
        error_text = (
            "The model `qwen2.5:3b` is not available in Ollama. "
            "Run `ollama pull qwen2.5:3b` in a terminal, then try again."
        )

        def fake_stream(self: Any, *, model: str, messages: list[dict[str, str]], temperature: float):
            calls.append({"model": model, "messages": messages, "temperature": temperature})
            if len(calls) == 1:
                raise OllamaModelNotFoundError(error_text)
            yield "Recovered."

        app = _start_app(monkeypatch, stream=fake_stream)
        app = _send_chat(app, "First attempt")

        conversation = app.session_state["conversation"]
        assert [item.value for item in app.error] == [error_text]
        assert [(m.role, m.is_error) for m in conversation.messages] == [
            ("user", False),
            ("assistant", True),
        ]
        assert conversation.turns == []

        # A plain rerun must keep showing the stored error notice.
        app = app.run()
        assert [item.value for item in app.error] == [error_text]

        app = _send_chat(app, "Second attempt")

        assert list(app.exception) == []
        assert len(calls) == 2
        assert calls[1]["messages"] == [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "Second attempt"},
        ]
        assert all("not available" not in message["content"] for message in calls[1]["messages"])
        assert len(conversation.turns) == 1
        assert conversation.turns[0].prompt == "Second attempt"
        assert conversation.turns[0].reply == "Recovered."

    def test_interrupted_reply_is_kept_visible_but_not_sent_to_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []
        error_text = (
            "The connection to Ollama was interrupted before the response "
            "finished. Make sure Ollama is still running, then try again."
        )

        def fake_stream(self: Any, *, model: str, messages: list[dict[str, str]], temperature: float):
            calls.append({"model": model, "messages": messages, "temperature": temperature})
            if len(calls) == 1:
                yield "Partial "
                raise OllamaStreamError(error_text)
            yield "Complete answer."

        app = _start_app(monkeypatch, stream=fake_stream)
        app = _send_chat(app, "First attempt")

        conversation = app.session_state["conversation"]
        assert list(app.exception) == []
        assert [(m.content, m.is_error) for m in conversation.messages] == [
            ("First attempt", False),
            ("Partial ", False),
            (error_text, True),
        ]
        assert conversation.turns == []
        assert error_text in [item.value for item in app.error]
        # AppTest trims the trailing space when reporting rendered Markdown.
        assert "Partial" in [item.value for item in app.markdown]

        app = _send_chat(app, "Second attempt")

        assert len(calls) == 2
        assert calls[1]["messages"] == [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "Second attempt"},
        ]
        assert len(conversation.turns) == 1
        assert conversation.turns[0].reply == "Complete answer."

    def test_empty_model_response_shows_error_without_creating_turn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []

        def fake_stream(self: Any, **kwargs: Any):
            calls.append(kwargs)
            if False:  # pragma: no cover - makes this a generator with no chunks
                yield ""

        app = _start_app(monkeypatch, stream=fake_stream)
        app = _send_chat(app, "Hello")

        conversation = app.session_state["conversation"]
        assert list(app.exception) == []
        assert len(calls) == 1
        assert [(m.role, m.is_error) for m in conversation.messages] == [
            ("user", False),
            ("assistant", True),
        ]
        assert "empty response" in conversation.messages[1].content
        assert conversation.turns == []
        assert any("empty response" in item.value for item in app.error)

    def test_empty_system_prompt_blocks_request_and_keeps_history_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []

        def fake_stream(self: Any, **kwargs: Any):
            calls.append(kwargs)
            yield "Should not be called."

        app = _start_app(monkeypatch, stream=fake_stream)
        app.sidebar.text_area[0].set_value("   ")
        app = app.run()
        app = _send_chat(app, "Hello")

        conversation = app.session_state["conversation"]
        assert list(app.exception) == []
        assert calls == []
        assert conversation.messages == []
        assert conversation.turns == []
        assert [item.value for item in app.error] == ["System prompt cannot be empty."]

    def test_invalid_configuration_shows_error_instead_of_app(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _start_app(monkeypatch, env={"OLLAMA_BASE_URL": "ftp://invalid"})

        assert list(app.exception) == []
        assert len(app.chat_input) == 0
        assert len(app.error) == 1
        assert app.error[0].value.startswith("Configuration error: OLLAMA_BASE_URL")
        assert len(app.sidebar.selectbox) == 0

    def test_omitted_history_is_reported_after_successful_reply(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first_reply = "r" * 50

        def fake_stream(self: Any, **kwargs: Any):
            yield first_reply if kwargs["messages"][-1]["content"].startswith("p") else "Done."

        app = _start_app(
            monkeypatch,
            stream=fake_stream,
            env={"MAX_PROMPT_CHARS": "100", "MAX_CONTEXT_CHARS": "200"},
            timeout=40,
        )

        # Shrink the system prompt to leave room for one small turn.
        app.sidebar.text_area[0].set_value("System")
        app = app.run()
        app = _send_chat(app, "p" * 50, timeout=40)
        assert app.session_state["conversation"].turns[0].reply == first_reply

        app = _send_chat(app, "q" * 100, timeout=40)

        conversation = app.session_state["conversation"]
        assert list(app.exception) == []
        assert [turn.reply for turn in conversation.turns] == [first_reply, "Done."]
        assert len(conversation.messages) == 4
        captions = [item.value for item in app.caption]
        assert any(
            "1 older conversation turn was left out of the model context" in caption
            for caption in captions
        )
