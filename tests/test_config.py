"""Unit tests for environment-driven configuration."""

from __future__ import annotations

import pytest

from chatbot.config import (
    DEFAULT_CHAT_TIMEOUT_SECONDS,
    DEFAULT_HEALTH_TIMEOUT_SECONDS,
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_PROMPT_CHARS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_OPTIONS,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_SYSTEM_PROMPT,
    ConfigurationError,
    Settings,
    load_settings,
)


class TestDefaults:
    def test_defaults_match_reference_configuration(self) -> None:
        settings = load_settings({})

        assert settings.ollama_base_url == DEFAULT_OLLAMA_BASE_URL == "http://localhost:11434"
        assert settings.default_model == DEFAULT_MODEL == "qwen2.5:3b"
        assert settings.model_options == DEFAULT_MODEL_OPTIONS
        assert settings.model_options[0] == settings.default_model
        assert settings.health_timeout_seconds == DEFAULT_HEALTH_TIMEOUT_SECONDS == 3.0
        assert settings.chat_timeout_seconds == DEFAULT_CHAT_TIMEOUT_SECONDS == 120.0
        assert settings.max_prompt_chars == DEFAULT_MAX_PROMPT_CHARS == 4_000
        assert settings.max_context_chars == DEFAULT_MAX_CONTEXT_CHARS == 24_000

    def test_system_prompt_matches_reference(self) -> None:
        assert DEFAULT_SYSTEM_PROMPT == (
            "You are a helpful AI assistant. Explain concepts clearly and simply. "
            "When useful, respond with examples."
        )

    def test_blank_optional_values_fall_back_to_defaults(self) -> None:
        settings = load_settings(
            {
                "OLLAMA_BASE_URL": "  ",
                "OLLAMA_MODELS": " ",
                "OLLAMA_HEALTH_TIMEOUT_SECONDS": "",
                "OLLAMA_CHAT_TIMEOUT_SECONDS": " ",
                "MAX_PROMPT_CHARS": "",
                "MAX_CONTEXT_CHARS": "\t",
            }
        )

        assert settings == Settings()


class TestEnvironmentOverrides:
    def test_reads_all_supported_overrides(self) -> None:
        settings = load_settings(
            {
                "OLLAMA_BASE_URL": "https://ollama.example.test:8443/proxy/",
                "OLLAMA_MODEL": "mistral",
                "OLLAMA_MODELS": "gemma2, mistral, qwen2.5",
                "OLLAMA_HEALTH_TIMEOUT_SECONDS": "1.5",
                "OLLAMA_CHAT_TIMEOUT_SECONDS": "45",
                "MAX_PROMPT_CHARS": "1000",
                "MAX_CONTEXT_CHARS": "5000",
            }
        )

        assert settings.ollama_base_url == "https://ollama.example.test:8443/proxy"
        assert settings.default_model == "mistral"
        assert settings.model_options == ("mistral", "gemma2", "qwen2.5")
        assert settings.health_timeout_seconds == 1.5
        assert settings.chat_timeout_seconds == 45.0
        assert settings.max_prompt_chars == 1000
        assert settings.max_context_chars == 5000

    def test_custom_default_model_is_prepended_and_deduplicated(self) -> None:
        settings = load_settings(
            {"OLLAMA_MODEL": "phi3", "OLLAMA_MODELS": "mistral, phi3, llama3"}
        )

        assert settings.model_options == ("phi3", "mistral", "llama3")

    def test_custom_default_model_is_added_when_models_do_not_include_it(self) -> None:
        settings = load_settings({"OLLAMA_MODEL": "phi3"})
        assert settings.model_options == ("phi3", *DEFAULT_MODEL_OPTIONS)

    def test_custom_model_list_without_default_override_adds_default_first(self) -> None:
        settings = load_settings({"OLLAMA_MODELS": "mistral,llama3"})
        assert settings.model_options == ("qwen2.5:3b", "mistral", "llama3")

    def test_base_url_accepts_https(self) -> None:
        settings = load_settings({"OLLAMA_BASE_URL": "https://localhost:11434"})
        assert settings.ollama_base_url == "https://localhost:11434"


class TestInvalidValues:
    @pytest.mark.parametrize(
        "base_url",
        [
            "ftp://localhost:11434",
            "localhost:11434",
            "http://",
            "http://localhost:11434/?x=1",
            "http://localhost:11434/#frag",
            "http://local host:11434",
            "http://local\thost:11434",
            "http://:11434",
            "http://localhost:0",
        ],
    )
    def test_rejects_invalid_base_urls(self, base_url: str) -> None:
        with pytest.raises(ConfigurationError, match="OLLAMA_BASE_URL"):
            load_settings({"OLLAMA_BASE_URL": base_url})

    @pytest.mark.parametrize("port", ["notaport", "99999"])
    def test_rejects_base_url_with_invalid_port(self, port: str) -> None:
        with pytest.raises(ConfigurationError, match="valid port number"):
            load_settings({"OLLAMA_BASE_URL": f"http://localhost:{port}"})

    def test_accepts_ipv6_base_url(self) -> None:
        settings = load_settings({"OLLAMA_BASE_URL": "http://[::1]:11434"})
        assert settings.ollama_base_url == "http://[::1]:11434"

    @pytest.mark.parametrize("model", ["", "   "])
    def test_rejects_empty_default_model(self, model: str) -> None:
        with pytest.raises(ConfigurationError, match="OLLAMA_MODEL must not be empty"):
            load_settings({"OLLAMA_MODEL": model})

    def test_rejects_empty_model_list(self) -> None:
        with pytest.raises(ConfigurationError, match="OLLAMA_MODELS"):
            load_settings({"OLLAMA_MODELS": " , , "})

    @pytest.mark.parametrize(
        "name",
        ["OLLAMA_HEALTH_TIMEOUT_SECONDS", "OLLAMA_CHAT_TIMEOUT_SECONDS"],
    )
    @pytest.mark.parametrize("value", ["abc", "0", "-1", "nan", "inf", "-inf"])
    def test_rejects_invalid_timeouts(self, name: str, value: str) -> None:
        with pytest.raises(ConfigurationError, match=name):
            load_settings({name: value})

    @pytest.mark.parametrize("name", ["MAX_PROMPT_CHARS", "MAX_CONTEXT_CHARS"])
    @pytest.mark.parametrize("value", ["abc", "1.5", "0", "-10"])
    def test_rejects_invalid_character_limits(self, name: str, value: str) -> None:
        with pytest.raises(ConfigurationError, match=name):
            load_settings({name: value})

    def test_rejects_context_limit_smaller_than_twice_prompt_limit(self) -> None:
        with pytest.raises(
            ConfigurationError,
            match="at least twice MAX_PROMPT_CHARS",
        ):
            load_settings({"MAX_PROMPT_CHARS": "1000", "MAX_CONTEXT_CHARS": "1999"})

    def test_accepts_context_limit_equal_to_twice_prompt_limit(self) -> None:
        settings = load_settings(
            {"MAX_PROMPT_CHARS": "1000", "MAX_CONTEXT_CHARS": "2000"}
        )
        assert settings.max_context_chars == 2000

    def test_settings_are_immutable(self) -> None:
        settings = load_settings({})
        with pytest.raises(AttributeError):
            settings.default_model = "other"  # type: ignore[misc]
