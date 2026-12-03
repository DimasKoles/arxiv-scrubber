"""Parsing helpers for the arXiv identifier formats accepted by the app."""

from __future__ import annotations

import re
from dataclasses import dataclass

from arxiv_scrubber.domain.errors import InvalidArxivId

_ARXIV_ID = re.compile(r"(?P<id>(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Za-z\-]+)?/\d{7}))(?P<version>v\d+)?$")
_PREFIX = re.compile(r"(?:arXiv:|https://arxiv\.org/abs/)", re.IGNORECASE)
_ID_SEPARATOR = re.compile(r"[\s,]+")


@dataclass(frozen=True)
class ArxivId:
    """An arXiv identifier and its optional version."""

    id: str
    version: int | None


def parse_arxiv_id(text: str) -> ArxivId:
    """Parse a supported arXiv id, prefix, or abstract URL."""
    candidate = _PREFIX.sub("", text.strip(), count=1)
    match = _ARXIV_ID.fullmatch(candidate)
    if match is None:
        raise InvalidArxivId(text)

    version_text = match.group("version")
    return ArxivId(
        id=match.group("id"),
        version=int(version_text[1:]) if version_text is not None else None,
    )


def split_ids(text: str) -> list[str]:
    """Split a comma- or whitespace-separated id list without reordering it."""
    seen: set[str] = set()
    ids: list[str] = []
    for candidate in _ID_SEPARATOR.split(text.strip()):
        if candidate and candidate not in seen:
            seen.add(candidate)
            ids.append(candidate)
    return ids
