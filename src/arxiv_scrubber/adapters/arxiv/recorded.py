"""Fixture-backed arXiv source for tests without network access."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

from arxiv_scrubber.adapters.arxiv.export_api import parse_papers
from arxiv_scrubber.adapters.arxiv.fulltext import html_to_text
from arxiv_scrubber.adapters.arxiv.rss import parse_listing
from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable, FullText, Listing, PaperMeta
from arxiv_scrubber.domain.arxiv_ids import parse_arxiv_id
from arxiv_scrubber.domain.errors import InvalidArxivId


class RecordedArxivSource:
    """Replay recorded RSS, API, and full-text responses from a fixture directory."""

    def __init__(self, fixture_dir: Path) -> None:
        self._fixture_dir = fixture_dir

    def fetch_listing(self, category: str) -> Listing:
        return parse_listing(self._read("listing", f"{category}.xml"))

    def lookup(self, ids: list[str]) -> dict[str, PaperMeta | None]:
        papers = {paper.arxiv_id: paper for paper in parse_papers(self._read("lookup.xml"))}
        found: dict[str, PaperMeta | None] = {}
        for arxiv_id in ids:
            try:
                found[arxiv_id] = papers.get(parse_arxiv_id(arxiv_id).id)
            except InvalidArxivId:
                found[arxiv_id] = None
        return found

    def list_period(self, category: str, start: date, end: date) -> Iterator[PaperMeta]:
        del start, end
        yield from parse_papers(self._read("period", f"{category}.xml"))

    def count_period(self, category: str, start: date, end: date) -> int:
        return len(list(self.list_period(category, start, end)))

    def fetch_full_text(self, arxiv_id: str, version: int) -> FullText:
        name = f"{arxiv_id}v{version}"
        html_path = self._fixture_dir / "fulltext" / f"{name}.html"
        if html_path.exists():
            return FullText(source="html", text=html_to_text(html_path.read_text(encoding="utf-8")))
        pdf_path = self._fixture_dir / "fulltext" / f"{name}.pdf.txt"
        if pdf_path.exists():
            return FullText(source="pdf", text=pdf_path.read_text(encoding="utf-8"))
        raise ArxivUnavailable("Recorded arXiv full text is unavailable.")

    def _read(self, *parts: str) -> str:
        path = self._fixture_dir.joinpath(*parts)
        try:
            return path.read_text(encoding="utf-8")
        except OSError as error:
            raise ArxivUnavailable("Recorded arXiv response is unavailable.") from error
