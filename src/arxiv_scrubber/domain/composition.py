"""Safe, aggregate-only descriptions of language-model inputs."""

from __future__ import annotations

import json
from collections.abc import Sequence
from enum import StrEnum


class CompositionKind(StrEnum):
    """The closed vocabulary permitted in persisted call compositions."""

    ABSTRACT = "abstract"
    FULL_TEXT = "full_text"
    TITLE = "title"
    CLAIM = "claim"
    TOPIC = "topic"
    DRAFT_PART = "draft_part"
    QUESTION = "question"
    PAPER_CARD = "paper_card"
    PROBE = "probe"


Composition = Sequence[tuple[CompositionKind | str, int, int]]


def serialize_composition(composition: Composition | None) -> str | None:
    """Validate and encode only input kinds, counts, and character totals.

    The accepted tuple shape deliberately leaves no place for caller-provided text.
    """
    if composition is None:
        return None
    values: list[list[object]] = []
    for kind, count, chars in composition:
        try:
            safe_kind = CompositionKind(kind)
        except ValueError as error:
            raise ValueError(f"unknown composition kind: {kind!r}") from error
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("composition count must be a non-negative integer")
        if not isinstance(chars, int) or isinstance(chars, bool) or chars < 0:
            raise ValueError("composition chars must be a non-negative integer")
        values.append([safe_kind, count, chars])
    return json.dumps(values, separators=(",", ":"))
