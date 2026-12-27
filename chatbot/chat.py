"""Conversation state, input validation, and model-context helpers.

This module has no Streamlit or HTTP dependencies so its behavior can be
tested independently of the user interface.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Role = Literal["user", "assistant"]


class ValidationError(ValueError):
    """Raised when prompt text is empty or too long."""


@dataclass(frozen=True)
class ChatMessage:
    """A message shown in the chat history."""

    role: Role
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ChatTurn:
    """A successful user/assistant exchange eligible for model context."""

    prompt: str
    reply: str


class Conversation:
    """Session-scoped conversation state.

    ``messages`` contains everything the user sees, including error notices and
    incomplete replies. ``turns`` contains only successful exchanges, so error
    text and cut-off replies are never sent back to the model as history.
    """

    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []
        self.turns: list[ChatTurn] = []

    def add_user_message(self, content: str) -> None:
        """Add a user prompt to the visible history."""
        self.messages.append(ChatMessage(role="user", content=content))

    def complete_turn(self, *, prompt: str, reply: str) -> None:
        """Record a successful exchange in both visible and model history."""
        self.messages.append(ChatMessage(role="assistant", content=reply))
        self.turns.append(ChatTurn(prompt=prompt, reply=reply))

    def add_partial_reply(self, content: str) -> None:
        """Keep an interrupted reply visible without adding it to model context."""
        self.messages.append(ChatMessage(role="assistant", content=content))

    def add_error(self, content: str) -> None:
        """Add an error notice to the visible history only."""
        self.messages.append(
            ChatMessage(role="assistant", content=content, is_error=True)
        )

    def clear(self) -> None:
        """Remove all visible history and model context."""
        self.messages.clear()
        self.turns.clear()


def validate_prompt_text(text: str, *, max_chars: int, label: str) -> str:
    """Return cleaned prompt text or raise ``ValidationError``."""

    cleaned = (text or "").strip()
    if not cleaned:
        raise ValidationError(f"{label} cannot be empty.")
    if len(cleaned) > max_chars:
        raise ValidationError(
            f"{label} is too long: {len(cleaned):,} characters. "
            f"The limit is {max_chars:,} characters."
        )
    return cleaned


def build_model_messages(
    *,
    system_prompt: str,
    turns: Sequence[ChatTurn],
    user_prompt: str,
    max_context_chars: int,
) -> tuple[list[dict[str, str]], int]:
    """Build the Ollama message list within the configured character budget.

    The system prompt and the current user prompt are always included. Complete
    past turns are added from newest to oldest while they fit. Older turns are
    omitted as whole exchanges so the request never starts with an assistant
    message. The function returns ``(messages, omitted_turns)``.
    """

    remaining_chars = max_context_chars - len(system_prompt) - len(user_prompt)
    if remaining_chars < 0:
        raise ValueError(
            "The system prompt and current message exceed the context limit."
        )

    selected_newest_first: list[ChatTurn] = []
    for turn in reversed(turns):
        turn_chars = len(turn.prompt) + len(turn.reply)
        if turn_chars > remaining_chars:
            break
        selected_newest_first.append(turn)
        remaining_chars -= turn_chars

    selected_turns = list(reversed(selected_newest_first))

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt}
    ]
    for turn in selected_turns:
        messages.append({"role": "user", "content": turn.prompt})
        messages.append({"role": "assistant", "content": turn.reply})
    messages.append({"role": "user", "content": user_prompt})

    omitted_turns = len(turns) - len(selected_turns)
    return messages, omitted_turns
