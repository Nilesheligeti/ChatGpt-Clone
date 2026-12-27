"""Application settings loaded from environment variables."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_MODEL_OPTIONS = (
    "qwen2.5:3b",
    "llama3.2",
    "llama3.1",
    "llama3",
    "mistral",
    "gemma2",
    "qwen2.5",
)
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Explain concepts clearly and simply. "
    "When useful, respond with examples."
)
DEFAULT_HEALTH_TIMEOUT_SECONDS = 3.0
DEFAULT_CHAT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_PROMPT_CHARS = 4_000
DEFAULT_MAX_CONTEXT_CHARS = 24_000


class ConfigurationError(ValueError):
    """Raised when an environment setting is invalid."""


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the chat application."""

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    default_model: str = DEFAULT_MODEL
    model_options: tuple[str, ...] = DEFAULT_MODEL_OPTIONS
    health_timeout_seconds: float = DEFAULT_HEALTH_TIMEOUT_SECONDS
    chat_timeout_seconds: float = DEFAULT_CHAT_TIMEOUT_SECONDS
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Load and validate settings from environment variables.

    Missing variables fall back to the local-development defaults. Invalid
    values raise ``ConfigurationError`` with an actionable message.
    """

    values = os.environ if env is None else env

    base_url = _read_base_url(values)
    default_model = _read_non_empty(values, "OLLAMA_MODEL", DEFAULT_MODEL)
    model_options = _read_model_options(values, default_model)
    health_timeout = _read_positive_float(
        values,
        "OLLAMA_HEALTH_TIMEOUT_SECONDS",
        DEFAULT_HEALTH_TIMEOUT_SECONDS,
    )
    chat_timeout = _read_positive_float(
        values,
        "OLLAMA_CHAT_TIMEOUT_SECONDS",
        DEFAULT_CHAT_TIMEOUT_SECONDS,
    )
    max_prompt_chars = _read_positive_int(
        values,
        "MAX_PROMPT_CHARS",
        DEFAULT_MAX_PROMPT_CHARS,
    )
    max_context_chars = _read_positive_int(
        values,
        "MAX_CONTEXT_CHARS",
        DEFAULT_MAX_CONTEXT_CHARS,
    )

    if max_context_chars < max_prompt_chars * 2:
        raise ConfigurationError(
            "MAX_CONTEXT_CHARS must be at least twice MAX_PROMPT_CHARS so that "
            "the system prompt and the current message always fit in the context."
        )

    return Settings(
        ollama_base_url=base_url,
        default_model=default_model,
        model_options=model_options,
        health_timeout_seconds=health_timeout,
        chat_timeout_seconds=chat_timeout,
        max_prompt_chars=max_prompt_chars,
        max_context_chars=max_context_chars,
    )


def _read_base_url(env: Mapping[str, str]) -> str:
    raw_value = env.get("OLLAMA_BASE_URL")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_OLLAMA_BASE_URL

    candidate = raw_value.strip().rstrip("/")
    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise ConfigurationError(
            "OLLAMA_BASE_URL must use a valid port number "
            "(for example, http://localhost:11434)."
        ) from exc

    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or port == 0
        or parsed.query
        or parsed.fragment
        or any(character.isspace() for character in candidate)
    ):
        raise ConfigurationError(
            "OLLAMA_BASE_URL must be an http:// or https:// URL with a host and "
            "no query string or fragment (for example, http://localhost:11434)."
        )

    return candidate


def _read_non_empty(env: Mapping[str, str], name: str, default: str) -> str:
    raw_value = env.get(name)
    if raw_value is None:
        return default

    value = raw_value.strip()
    if not value:
        raise ConfigurationError(f"{name} must not be empty.")
    return value


def _read_model_options(env: Mapping[str, str], default_model: str) -> tuple[str, ...]:
    raw_value = env.get("OLLAMA_MODELS")
    if raw_value is None or not raw_value.strip():
        configured_models = list(DEFAULT_MODEL_OPTIONS)
    else:
        configured_models = [
            model.strip() for model in raw_value.split(",") if model.strip()
        ]
        if not configured_models:
            raise ConfigurationError(
                "OLLAMA_MODELS must contain at least one comma-separated model name."
            )

    # The default model is always first, so index 0 in the sidebar selects it.
    ordered_models = list(dict.fromkeys([default_model, *configured_models]))
    return tuple(ordered_models)


def _read_positive_float(
    env: Mapping[str, str],
    name: str,
    default: float,
) -> float:
    raw_value = env.get(name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ConfigurationError(
            f"{name} must be a number (received {raw_value!r})."
        ) from exc

    if not math.isfinite(value) or value <= 0:
        raise ConfigurationError(f"{name} must be a finite number greater than 0.")
    return value


def _read_positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw_value = env.get(name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ConfigurationError(
            f"{name} must be a whole number (received {raw_value!r})."
        ) from exc

    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than 0.")
    return value
