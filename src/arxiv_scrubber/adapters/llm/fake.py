"""Deterministic chat-model fake for service tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

from pydantic import BaseModel

from arxiv_scrubber.adapters.llm.client import Usage

T = TypeVar("T", bound=BaseModel)


class FakeChatModel:
    """Return queued replies and fixed request estimates without network access."""

    def __init__(self, replies: Sequence[object], *, prices: dict[str, int]) -> None:
        self._replies = list(replies)
        self._prices = prices
        self.calls: list[dict[str, object]] = []

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        del prompt_chars, max_tokens
        return self._prices.get(model)

    def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int,
        repair_of: str | None = None,
    ) -> tuple[T, Usage]:
        self.calls.append(
            {"model": model, "system": system, "user": user, "max_tokens": max_tokens, "repair_of": repair_of}
        )
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if not isinstance(reply, tuple) or len(reply) != 2 or not isinstance(reply[1], Usage):
            raise AssertionError("FakeChatModel replies must be (value, Usage) pairs or exceptions.")
        value, usage = reply
        return schema.model_validate(value), usage
