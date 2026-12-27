"""Streamlit chat interface for a locally running Ollama model."""

from __future__ import annotations

import logging
import os
import time

import streamlit as st

from chatbot.chat import (
    Conversation,
    ValidationError,
    build_model_messages,
    validate_prompt_text,
)
from chatbot.config import (
    DEFAULT_SYSTEM_PROMPT,
    ConfigurationError,
    Settings,
    load_settings,
)
from chatbot.ollama import OllamaClient, OllamaError

APP_TITLE = "Chatbot"
DEVELOPER_NAME = "Eligeti Nilesh"
GITHUB_USERNAME = "Nilesheligeti"
WELCOME_MESSAGE = "Hello! I'm your AI chatbot. How can I help you today?"
CHAT_INPUT_PLACEHOLDER = "Type your message..."
TEMPERATURE_MIN = 0.0
TEMPERATURE_MAX = 1.0
TEMPERATURE_DEFAULT = 0.7
TEMPERATURE_STEP = 0.1
UNEXPECTED_ERROR_MESSAGE = (
    "Something went wrong while generating the response. "
    "Check the application logs for details."
)
EMPTY_RESPONSE_MESSAGE = (
    "Ollama returned an empty response. Try rephrasing your message or "
    "choosing another model."
)
CONTEXT_ERROR_MESSAGE = (
    "The message could not be prepared for Ollama. "
    "Check the application logs for details."
)

_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

PAGE_HTML = """
<style>
.block-container { max-width: 850px; padding-top: 2rem; }
.hero-card {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 18px;
    padding: 24px;
    margin-top: 16px;
}
.hero-header { display: flex; align-items: center; gap: 14px; }
.brand-icon {
    width: 52px;
    height: 52px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 12px;
    background-color: #dbeafe;
    border: 1px solid rgba(96, 165, 250, 0.45);
    font-size: 26px;
    line-height: 1;
}
.brand-title { font-size: 32px; font-weight: 700; color: #f8fafc; line-height: 1.2; }
.brand-subtitle { font-size: 16px; color: #cbd5e1; margin-top: 4px; }
.stButton button {
    border-radius: 10px;
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 600;
    border: 1px solid #2563eb;
}
.stButton button:hover { background-color: #1d4ed8; border-color: #1d4ed8; color: #ffffff; }
@media (max-width: 640px) {
    .block-container { padding-top: 1rem; }
    .hero-card { margin-top: 8px; padding: 18px; border-radius: 14px; }
    .brand-icon { width: 44px; height: 44px; border-radius: 10px; font-size: 22px; }
    .brand-title { font-size: 26px; }
    .brand-subtitle { font-size: 15px; }
}
</style>
<div class="hero-card">
    <div class="hero-header">
        <div class="brand-icon" aria-hidden="true">🤖</div>
        <div>
            <div class="brand-title">Chatbot</div>
            <div class="brand-subtitle">A locally powered AI chatbot</div>
        </div>
    </div>
</div>
"""


def _configure_logging() -> None:
    """Configure application logging without exposing prompts or replies."""

    level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    level = _LOG_LEVELS.get(level_name, logging.INFO)
    root_logger = logging.getLogger()

    if root_logger.handlers:
        root_logger.setLevel(level)
    else:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )


_configure_logging()
logger = logging.getLogger("chatbot.app")


def _clear_chat() -> None:
    """Clear the current session's visible history and model context."""

    conversation: Conversation = st.session_state["conversation"]
    conversation.clear()
    logger.info("Chat history cleared by user")


def _render_chat_turn(
    *,
    conversation: Conversation,
    client: OllamaClient,
    settings: Settings,
    model: str,
    temperature: float,
    system_prompt: str,
    prompt: str,
) -> None:
    """Validate one user turn, stream the reply, and update conversation state."""

    try:
        user_prompt = validate_prompt_text(
            prompt,
            max_chars=settings.max_prompt_chars,
            label="Message",
        )
        clean_system_prompt = validate_prompt_text(
            system_prompt,
            max_chars=settings.max_prompt_chars,
            label="System prompt",
        )
    except ValidationError as exc:
        logger.info("Input validation failed: %s", exc)
        st.error(str(exc))
        return

    conversation.add_user_message(user_prompt)
    with st.chat_message("user"):
        st.markdown(user_prompt)

    try:
        model_messages, omitted_turns = build_model_messages(
            system_prompt=clean_system_prompt,
            turns=conversation.turns,
            user_prompt=user_prompt,
            max_context_chars=settings.max_context_chars,
        )
    except ValueError:
        logger.exception("Could not build the model request within the context limit")
        conversation.add_error(CONTEXT_ERROR_MESSAGE)
        st.error(CONTEXT_ERROR_MESSAGE)
        return

    partial_chunks: list[str] = []

    def response_chunks():
        for chunk in client.stream_chat(
            model=model,
            messages=model_messages,
            temperature=temperature,
        ):
            partial_chunks.append(chunk)
            yield chunk

    if omitted_turns:
        logger.info("Context limit omitted %d older turn(s)", omitted_turns)

    started_at = time.perf_counter()
    logger.info(
        "Chat request started: model=%s, messages=%d, omitted_turns=%d, "
        "prompt_chars=%d, temperature=%s",
        model,
        len(model_messages),
        omitted_turns,
        len(user_prompt),
        temperature,
    )

    with st.chat_message("assistant"):
        try:
            result = st.write_stream(response_chunks(), cursor="▌")
        except OllamaError as exc:
            _store_interrupted_reply(conversation, partial_chunks)
            error_message = str(exc)
            conversation.add_error(error_message)
            st.error(error_message)
            logger.warning(
                "Chat request failed: model=%s, error_type=%s, message=%s",
                model,
                type(exc).__name__,
                error_message,
            )
            return
        except Exception:
            _store_interrupted_reply(conversation, partial_chunks)
            conversation.add_error(UNEXPECTED_ERROR_MESSAGE)
            st.error(UNEXPECTED_ERROR_MESSAGE)
            logger.exception("Unexpected error during chat request: model=%s", model)
            return

        reply = _stream_result_to_text(result)
        if not reply.strip():
            conversation.add_error(EMPTY_RESPONSE_MESSAGE)
            st.error(EMPTY_RESPONSE_MESSAGE)
            logger.warning("Chat request returned an empty response: model=%s", model)
            return

        conversation.complete_turn(prompt=user_prompt, reply=reply)
        elapsed_seconds = time.perf_counter() - started_at
        logger.info(
            "Chat request completed: model=%s, response_chars=%d, duration_seconds=%.2f",
            model,
            len(reply),
            elapsed_seconds,
        )

        if omitted_turns:
            turn_word = "turn was" if omitted_turns == 1 else "turns were"
            st.caption(
                f"Note: {omitted_turns} older conversation {turn_word} left out "
                "of the model context to stay within the configured limit."
            )


def _store_interrupted_reply(
    conversation: Conversation,
    partial_chunks: list[str],
) -> None:
    partial_text = "".join(partial_chunks)
    if partial_text.strip():
        conversation.add_partial_reply(partial_text)


def _stream_result_to_text(result: object) -> str:
    """Convert the return value of ``st.write_stream`` into plain text."""

    if isinstance(result, str):
        return result
    if isinstance(result, list):
        return "".join(str(item) for item in result)
    return ""


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🤖",
    layout="centered",
)

# The HTML below is a fixed, trusted string. No user or model text is inserted
# into it. st.html sanitizes it and ignores JavaScript by default.
st.html(PAGE_HTML)

try:
    settings = load_settings()
except ConfigurationError as exc:
    logger.error("Invalid configuration: %s", exc)
    st.error(f"Configuration error: {exc}")
    st.stop()

client = OllamaClient(
    base_url=settings.ollama_base_url,
    health_timeout_seconds=settings.health_timeout_seconds,
    chat_timeout_seconds=settings.chat_timeout_seconds,
)

if "conversation" not in st.session_state:
    st.session_state["conversation"] = Conversation()
conversation: Conversation = st.session_state["conversation"]

with st.sidebar:
    st.title("Chatbot Settings")

    selected_model = st.selectbox(
        "AI Model",
        options=settings.model_options,
        index=0,
        key="model",
    )

    temperature = st.slider(
        "Temperature / Creativity",
        min_value=TEMPERATURE_MIN,
        max_value=TEMPERATURE_MAX,
        value=TEMPERATURE_DEFAULT,
        step=TEMPERATURE_STEP,
        help="0 = focused/robotic, 1 = creative",
        key="temperature",
    )

    system_prompt = st.text_area(
        "System Prompt",
        value=DEFAULT_SYSTEM_PROMPT,
        height=120,
        max_chars=settings.max_prompt_chars,
        key="system_prompt",
    )

    st.button("Clear Chat", on_click=_clear_chat, key="clear_chat")

    st.markdown("---")
    st.caption(f"Developed by {DEVELOPER_NAME}")
    st.caption(f"GitHub: {GITHUB_USERNAME}")

if not client.is_healthy():
    logger.warning("Ollama health check failed for %s", settings.ollama_base_url)
    st.error(
        f"Ollama is not running or not reachable at {settings.ollama_base_url}. "
        "Please open a terminal and run: ollama serve"
    )
    st.info(f"Then pull a model using: ollama pull {settings.default_model}")
    st.stop()

prompt = st.chat_input(
    CHAT_INPUT_PLACEHOLDER,
    max_chars=settings.max_prompt_chars,
    key="chat_input",
)

# Show the welcome message only before the first turn, not while a prompt is
# being handled in this rerun.
if not conversation.messages and not prompt:
    with st.chat_message("assistant"):
        st.markdown(WELCOME_MESSAGE)

for message in conversation.messages:
    with st.chat_message(message.role):
        if message.is_error:
            st.error(message.content)
        else:
            st.markdown(message.content)

if prompt:
    _render_chat_turn(
        conversation=conversation,
        client=client,
        settings=settings,
        model=selected_model,
        temperature=temperature,
        system_prompt=system_prompt,
        prompt=prompt,
    )
