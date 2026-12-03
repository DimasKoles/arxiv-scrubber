"""Normalisation and evidence checks for quoted paper passages."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")
_HYPHENATED_LINE_BREAK = re.compile(r"(?<=\w)-\s+(?=\w)")
_PUNCTUATION_TRANSLATION = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "―": "-",
    }
)


def normalise(text: str) -> str:
    """Return a comparison form tolerant of common typography and spacing changes."""
    normalised = unicodedata.normalize("NFKC", text).translate(_PUNCTUATION_TRANSLATION)
    normalised = _HYPHENATED_LINE_BREAK.sub("", normalised)
    return _WHITESPACE.sub(" ", normalised).strip().lower()


def quote_found(quote: str | None, text: str) -> bool:
    """Whether a substantial quoted passage occurs in the paper text."""
    if quote is None:
        return False
    normalised_quote = normalise(quote)
    return len(normalised_quote) >= 20 and normalised_quote in normalise(text)
