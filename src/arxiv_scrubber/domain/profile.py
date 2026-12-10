"""Validation rules for a researcher's interest profile."""

from __future__ import annotations

import re
from collections.abc import Sequence

from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.domain.messages import Message

_CATEGORY_CODE = re.compile(r"^[a-z\-]+(?:\.[A-Za-z\-]+)?$")


def is_category_code(value: str) -> bool:
    """Tell whether a value has the shape of an arXiv category code."""
    return _CATEGORY_CODE.fullmatch(value) is not None


def validate_profile(
    categories: Sequence[str],
    topics: Sequence[str],
    keywords: Sequence[str],
    methods: Sequence[str] = (),
    method_categories: Sequence[str] = (),
) -> None:
    """Validate the categories and free-text entries in an interest profile."""
    if not categories:
        raise ProfileInvalid(Message("profile.category_required"))
    for category in categories:
        if _CATEGORY_CODE.fullmatch(category) is None:
            raise ProfileInvalid(Message("profile.category_invalid"))
    _validate_texts(topics, "topic")
    _validate_texts(keywords, "keyword")
    validate_methods(methods)
    _validate_method_categories(categories, method_categories)


def _validate_texts(values: Sequence[str], kind: str) -> None:
    for value in values:
        if not 1 <= len(value) <= 500:
            raise ProfileInvalid(Message("profile.text_length", {"kind": kind}))


def validate_methods(methods: Sequence[str]) -> None:
    """Validate each method's length and reject case-insensitive duplicates."""
    seen: set[str] = set()
    for method in methods:
        text = method.strip()
        if not 1 <= len(text) <= 200:
            raise ProfileInvalid(Message("profile.method_length", {"method": text}))
        key = text.casefold()
        if key in seen:
            raise ProfileInvalid(Message("profile.method_duplicate", {"method": text}))
        seen.add(key)


def _validate_method_categories(categories: Sequence[str], method_categories: Sequence[str]) -> None:
    subscribed = set(categories)
    seen: set[str] = set()
    for category in method_categories:
        if _CATEGORY_CODE.fullmatch(category) is None:
            raise ProfileInvalid(Message("profile.method_category_invalid", {"category": category}))
        if category in seen:
            raise ProfileInvalid(Message("profile.method_category_duplicate", {"category": category}))
        if category in subscribed:
            raise ProfileInvalid(Message("profile.method_category_subscribed", {"category": category}))
        seen.add(category)
