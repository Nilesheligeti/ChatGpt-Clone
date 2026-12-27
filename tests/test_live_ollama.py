"""Live integration tests against a real Ollama server.

These tests are skipped automatically when Ollama is not running or the
selected model is not installed. Set OLLAMA_BASE_URL and OLLAMA_TEST_MODEL to
point at a different local server or model.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from chatbot.ollama import OllamaClient

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
MODEL = os.getenv("OLLAMA_TEST_MODEL", "qwen2.5:3b").strip() or "qwen2.5:3b"
BASE_URL = (os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip() or "http://localhost:11434").rstrip("/")

pytestmark = pytest.mark.integration


def _require_live_ollama() -> None:
    client = OllamaClient(
        base_url=BASE_URL,
        health_timeout_seconds=3,
        chat_timeout_seconds=180,
    )
    if not client.is_healthy():
        pytest.skip(f"Ollama is not running at {BASE_URL}")

    try:
        response = requests.get(f"{BASE_URL}/api/tags", timeout=5)
        response.raise_for_status()
        installed = {
            model.get("name")
            for model in response.json().get("models", [])
            if isinstance(model, dict)
        }
    except (requests.RequestException, ValueError) as exc:
        pytest.skip(f"Could not list installed Ollama models: {exc}")

    if MODEL not in installed:
        pytest.skip(f"Ollama model '{MODEL}' is not installed")


def test_live_health_check() -> None:
    _require_live_ollama()
    client = OllamaClient(
        base_url=BASE_URL,
        health_timeout_seconds=3,
        chat_timeout_seconds=180,
    )
    assert client.is_healthy() is True


def test_live_streaming_chat_returns_text_chunks() -> None:
    _require_live_ollama()
    client = OllamaClient(
        base_url=BASE_URL,
        health_timeout_seconds=3,
        chat_timeout_seconds=180,
    )

    chunks = list(
        client.stream_chat(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise assistant. Follow formatting instructions exactly.",
                },
                {"role": "user", "content": "Reply with exactly: LIVE_OK"},
            ],
            temperature=0.0,
        )
    )

    reply = "".join(chunks)
    print(f"\nLive client reply from {MODEL}: {reply!r}")
    assert chunks, "Expected at least one streamed text chunk"
    assert reply.strip(), "Expected a non-empty assistant reply"
    assert "LIVE_OK" in reply.upper()


def test_live_ui_chat_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_live_ollama()
    monkeypatch.setenv("OLLAMA_BASE_URL", BASE_URL)
    monkeypatch.setenv("OLLAMA_MODEL", MODEL)

    app = AppTest.from_file(str(APP_PATH), default_timeout=180).run()
    assert list(app.exception) == []
    assert list(app.error) == []
    assert len(app.chat_input) == 1

    app.sidebar.slider[0].set_value(0.0)
    app = app.run()

    app.chat_input[0].set_value("Reply with exactly: LIVE_UI_OK")
    app = app.run(timeout=180)

    assert list(app.exception) == []
    conversation = app.session_state["conversation"]
    assert len(conversation.turns) == 1
    reply = conversation.turns[0].reply
    print(f"\nLive UI reply from {MODEL}: {reply!r}")
    assert reply.strip(), "Expected a non-empty assistant reply"
    assert "LIVE_UI_OK" in reply.upper()
