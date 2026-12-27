"""Unit tests for conversation state, validation, and context budgeting."""

from __future__ import annotations

import pytest

from chatbot.chat import (
    ChatTurn,
    Conversation,
    ValidationError,
    build_model_messages,
    validate_prompt_text,
)


class TestValidatePromptText:
    def test_strips_and_returns_valid_text(self) -> None:
        assert (
            validate_prompt_text("  Explain gravity.  ", max_chars=50, label="Message")
            == "Explain gravity."
        )

    def test_accepts_text_at_exact_limit(self) -> None:
        text = "a" * 10
        assert validate_prompt_text(text, max_chars=10, label="Message") == text

    @pytest.mark.parametrize("value", ["", "   ", "\n\t "])
    def test_rejects_empty_or_whitespace_only_text(self, value: str) -> None:
        with pytest.raises(ValidationError, match="Message cannot be empty"):
            validate_prompt_text(value, max_chars=10, label="Message")

    def test_rejects_text_over_limit_with_counts(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            validate_prompt_text("x" * 12, max_chars=10, label="Message")

        message = str(exc_info.value)
        assert "Message is too long: 12 characters" in message
        assert "limit is 10 characters" in message

    def test_uses_label_in_empty_message(self) -> None:
        with pytest.raises(ValidationError, match="System prompt cannot be empty"):
            validate_prompt_text("  ", max_chars=10, label="System prompt")


class TestConversation:
    def test_starts_empty(self) -> None:
        conversation = Conversation()
        assert conversation.messages == []
        assert conversation.turns == []

    def test_complete_turn_adds_display_messages_and_model_turn(self) -> None:
        conversation = Conversation()
        conversation.add_user_message("Hello")
        conversation.complete_turn(prompt="Hello", reply="Hi there!")

        assert [(m.role, m.content, m.is_error) for m in conversation.messages] == [
            ("user", "Hello", False),
            ("assistant", "Hi there!", False),
        ]
        assert conversation.turns == [ChatTurn(prompt="Hello", reply="Hi there!")]

    def test_errors_are_visible_but_not_added_to_model_turns(self) -> None:
        conversation = Conversation()
        conversation.add_user_message("Hello")
        conversation.add_error("The model is missing.")

        assert len(conversation.messages) == 2
        assert conversation.messages[1].is_error is True
        assert conversation.messages[1].content == "The model is missing."
        assert conversation.turns == []

    def test_partial_reply_is_visible_but_not_added_to_model_turns(self) -> None:
        conversation = Conversation()
        conversation.add_user_message("Hello")
        conversation.add_partial_reply("Hi ")
        conversation.add_error("Connection interrupted.")

        assert [m.content for m in conversation.messages] == [
            "Hello",
            "Hi ",
            "Connection interrupted.",
        ]
        assert [m.is_error for m in conversation.messages] == [False, False, True]
        assert conversation.turns == []

    def test_clear_removes_visible_and_model_history(self) -> None:
        conversation = Conversation()
        conversation.add_user_message("Hello")
        conversation.complete_turn(prompt="Hello", reply="Hi")
        conversation.add_error("Later error")

        conversation.clear()

        assert conversation.messages == []
        assert conversation.turns == []


class TestBuildModelMessages:
    def setup_method(self) -> None:
        self.turns = [
            ChatTurn(prompt="first question", reply="first answer"),
            ChatTurn(prompt="second question", reply="second answer"),
        ]

    def test_includes_system_all_turns_and_current_prompt_when_they_fit(self) -> None:
        messages, omitted = build_model_messages(
            system_prompt="Be helpful.",
            turns=self.turns,
            user_prompt="third question",
            max_context_chars=500,
        )

        assert omitted == 0
        assert messages == [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": "second answer"},
            {"role": "user", "content": "third question"},
        ]

    def test_includes_exact_fit_at_budget_boundary(self) -> None:
        # system 3 + first turn 12 + current 6 = 21 characters.
        messages, omitted = build_model_messages(
            system_prompt="sys",
            turns=[ChatTurn(prompt="first", reply="answer")],
            user_prompt="second",
            max_context_chars=21,
        )

        assert omitted == 0
        assert [m["role"] for m in messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]

    def test_omits_oldest_turns_whole_when_budget_is_one_character_short(self) -> None:
        # system 3 + first turn 11 + current 6 = 20, so 19 is one short.
        messages, omitted = build_model_messages(
            system_prompt="sys",
            turns=[ChatTurn(prompt="first", reply="answer")],
            user_prompt="second",
            max_context_chars=19,
        )

        assert omitted == 1
        assert messages == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "second"},
        ]

    def test_drops_oldest_turns_until_remaining_ones_fit(self) -> None:
        limit = len("Be helpful.") + len("third question") + len("second question") + len(
            "second answer"
        )

        messages, omitted = build_model_messages(
            system_prompt="Be helpful.",
            turns=self.turns,
            user_prompt="third question",
            max_context_chars=limit,
        )

        assert omitted == 1
        assert messages == [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": "second answer"},
            {"role": "user", "content": "third question"},
        ]

    def test_never_splits_a_turn_when_only_assistant_reply_would_fit(self) -> None:
        budget = len("sys") + len("current") + len("a long reply")

        messages, omitted = build_model_messages(
            system_prompt="sys",
            turns=[ChatTurn(prompt="a long question", reply="a long reply")],
            user_prompt="current",
            max_context_chars=budget,
        )

        assert omitted == 1
        assert [m["role"] for m in messages] == ["system", "user"]

    def test_if_newest_turn_does_not_fit_all_turns_are_omitted(self) -> None:
        messages, omitted = build_model_messages(
            system_prompt="sys",
            turns=self.turns,
            user_prompt="now",
            max_context_chars=20,
        )

        assert omitted == 2
        assert messages == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "now"},
        ]

    def test_raises_if_system_prompt_and_current_prompt_exceed_budget(self) -> None:
        with pytest.raises(ValueError, match="exceed the context limit"):
            build_model_messages(
                system_prompt="system",
                turns=[],
                user_prompt="current",
                max_context_chars=5,
            )

    def test_empty_turns_returns_system_and_current_prompt(self) -> None:
        messages, omitted = build_model_messages(
            system_prompt="sys",
            turns=[],
            user_prompt="hello",
            max_context_chars=100,
        )

        assert omitted == 0
        assert messages == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]
