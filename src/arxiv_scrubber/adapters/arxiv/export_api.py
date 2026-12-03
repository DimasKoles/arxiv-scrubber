"""Parsing for the arXiv export API Atom responses."""

from __future__ import annotations

import xml.etree.ElementTree as StdElementTree
from datetime import datetime

from defusedxml import ElementTree

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable, PaperMeta
from arxiv_scrubber.domain.arxiv_ids import parse_arxiv_id
from arxiv_scrubber.domain.errors import InvalidArxivId

_ATOM = "{http://www.w3.org/2005/Atom}"
_OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"


def parse_papers(content: str) -> list[PaperMeta]:
    """Parse export API entries, preserving their current arXiv versions."""
    try:
        root = ElementTree.fromstring(content)
        return [paper for entry in root.findall(f"{_ATOM}entry") if (paper := _parse_entry(entry)) is not None]
    except (ElementTree.ParseError, InvalidArxivId, ValueError) as error:
        raise ArxivUnavailable("arXiv export response could not be parsed.") from error


def parse_total(content: str) -> int:
    """Read the total number of results an export API response reports for its query."""
    try:
        root = ElementTree.fromstring(content)
        total = root.find(f"{_OPENSEARCH}totalResults")
        if total is None or total.text is None:
            raise ValueError("missing totalResults")
        return int(total.text)
    except (ElementTree.ParseError, ValueError) as error:
        raise ArxivUnavailable("arXiv export response could not be parsed.") from error


def _parse_entry(entry: StdElementTree.Element[str]) -> PaperMeta | None:
    raw_id = _text(entry, "id")
    if "/api/errors#" in raw_id:
        return None
    identifier = parse_arxiv_id(raw_id.rsplit("/", maxsplit=1)[-1])
    published = _text(entry, "published")
    return PaperMeta(
        arxiv_id=identifier.id,
        version=identifier.version or 1,
        title=_text(entry, "title"),
        abstract=_text(entry, "summary"),
        authors=[_text(author, "name") for author in entry.findall(f"{_ATOM}author")],
        categories=[
            category.attrib["term"] for category in entry.findall(f"{_ATOM}category") if "term" in category.attrib
        ],
        submitted_at=datetime.fromisoformat(published.replace("Z", "+00:00")) if published else None,
    )


def _text(element: StdElementTree.Element[str], name: str) -> str:
    child = element.find(f"{_ATOM}{name}")
    return " ".join(child.text.split()) if child is not None and child.text else ""
