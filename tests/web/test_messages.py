"""Message-code rendering stays in the web layer."""

from __future__ import annotations

from babel.support import Translations

from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.web.messages import MESSAGE_TEXTS, render_message


def test_every_message_code_has_a_renderable_english_text() -> None:
    for code in MESSAGE_TEXTS:
        rendered = render_message(
            Message(
                code,
                {
                    "kind": "topic",
                    "method": "method",
                    "category": "cs.AI",
                    "max": 80,
                    "role": "reading",
                    "identifiers": "x",
                    "count": 2,
                },
            ),
            Translations(),
        )
        assert rendered and rendered != code


def test_message_params_and_plural_forms_are_rendered_through_the_catalog() -> None:
    assert render_message(Message("connection.label_length", {"max": 80}), Translations()) == (
        "Give the connection a name of 1 to 80 characters."
    )
    assert render_message(Message("methods.added", {"count": 1}), Translations()) == ("Added 1 method to your profile.")
    assert render_message(Message("methods.added", {"count": 2}), Translations()) == (
        "Added 2 methods to your profile."
    )


def test_unknown_message_is_safe_and_never_exposes_its_identifier(caplog) -> None:  # type: ignore[no-untyped-def]
    assert render_message(Message("internal.only"), Translations()) == "Something went wrong."
    assert "internal.only" in caplog.text
