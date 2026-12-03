"""Parsing for arXiv's category RSS feeds."""

from __future__ import annotations

import re
import xml.etree.ElementTree as StdElementTree
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Literal

from defusedxml import ElementTree

from arxiv_scrubber.adapters.arxiv.fulltext import html_to_text
from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable, Listing, ListingItem
from arxiv_scrubber.domain.arxiv_ids import parse_arxiv_id
from arxiv_scrubber.domain.errors import InvalidArxivId

_ARXIV_ID = re.compile(r"arXiv:([^\s(]+)", re.IGNORECASE)
_GUID_ID = re.compile(r"oai:arXiv\.org:([^\s]+)", re.IGNORECASE)
_FIELD = re.compile(
    r"(?:^|\s)(Title|Abstract):\s*(.*?)"
    r"(?=\s(?:Title|Authors|Categories|Comments|Journal-ref|DOI|Report-no|Abstract):|$)"
)


def parse_listing(content: str) -> Listing:
    """Parse a category feed into the adapter's listing value."""
    try:
        root = ElementTree.fromstring(content)
        channel = _child(root, "channel")
        if channel is None:
            raise ValueError("missing channel")
        announced = None
        for name in ("pubDate", "date", "lastBuildDate"):
            announced = _child(channel, name)
            if announced is not None:
                break
        if announced is None or not announced.text:
            raise ValueError("missing announcement date")
        items = [_parse_item(item) for item in _children(channel, "item")]
        return Listing(announce_date=_parse_date(announced.text), items=items)
    except (ElementTree.ParseError, InvalidArxivId, ValueError) as error:
        raise ArxivUnavailable("arXiv RSS response could not be parsed.") from error


def _parse_item(item: StdElementTree.Element[str]) -> ListingItem:
    description = html_to_text(_text(item, "description"))
    identifier = _ARXIV_ID.search(description) or _GUID_ID.search(_text(item, "guid"))
    if identifier is None:
        raise ValueError("missing arXiv id")
    arxiv_id = parse_arxiv_id(identifier.group(1))
    kind = _listing_kind(_text(item, "announce_type"))
    fields = {field: value for field, value in _FIELD.findall(description)}
    return ListingItem(
        arxiv_id=arxiv_id.id,
        version=arxiv_id.version or 1,
        kind=kind,
        title=_text(item, "title"),
        abstract=fields.get("Abstract", description),
        authors=[
            name
            for creator in _children(item, "creator", "author")
            if creator.text
            for name in (_normalise(author) for author in creator.text.split(","))
            if name
        ],
        categories=[_normalise(subject.text) for subject in _children(item, "subject", "category") if subject.text],
    )


def _listing_kind(value: str) -> Literal["new", "cross", "replaced"]:
    kinds: dict[str, Literal["new", "cross", "replaced"]] = {
        "new": "new",
        "cross": "cross",
        "replace": "replaced",
        "replace-cross": "replaced",
        "replaced": "replaced",
    }
    try:
        return kinds[value.lower()]
    except KeyError as error:
        raise ValueError("missing or unknown announcement type") from error


def _parse_date(value: str) -> date:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        return parsedate_to_datetime(value).date()


def _text(item: StdElementTree.Element[str], tag: str) -> str:
    child = _child(item, tag)
    return _normalise(child.text if child is not None and child.text else "")


def _child(element: StdElementTree.Element[str], *names: str) -> StdElementTree.Element[str] | None:
    return next((child for child in element if _local_name(child.tag) in names), None)


def _children(element: StdElementTree.Element[str], *names: str) -> list[StdElementTree.Element[str]]:
    return [child for child in element if _local_name(child.tag) in names]


def _local_name(tag: str) -> str:
    return tag.rsplit("}", maxsplit=1)[-1]


def _normalise(value: str) -> str:
    return " ".join(value.split())
