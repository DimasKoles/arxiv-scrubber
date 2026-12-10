"""Read arXiv's public category taxonomy page into (code, name, group) entries."""

from __future__ import annotations

from html.parser import HTMLParser

import httpx

from arxiv_scrubber.adapters.arxiv.ratelimit import process_rate_limiter
from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable
from arxiv_scrubber.domain.taxonomy import TaxonomyEntry, clean_entry

TAXONOMY_URL = "https://arxiv.org/category_taxonomy"
MIN_ENTRIES = 50
MAX_PAGE_BYTES = 2_000_000


class _TaxonomyParser(HTMLParser):
    """Collect category headings; the page lists them as h2 (group), h3 (archive) and h4 (code + name)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.entries: list[TaxonomyEntry] = []
        self._group = ""
        self._archive = ""
        self._heading: str | None = None
        self._in_span = False
        self._text: list[str] = []
        self._span: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "h2" and "accordion-head" in (dict(attrs).get("class") or ""):
            self._start(tag)
        elif tag in ("h3", "h4") and self._group:
            self._start(tag)
        elif tag == "span" and self._heading in ("h3", "h4"):
            self._in_span = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "span":
            self._in_span = False
        elif tag == self._heading:
            self._finish(tag)

    def handle_data(self, data: str) -> None:
        if self._heading is not None:
            (self._span if self._in_span else self._text).append(data)

    def _start(self, tag: str) -> None:
        self._heading = tag
        self._in_span = False
        self._text = []
        self._span = []

    def _finish(self, tag: str) -> None:
        text = " ".join("".join(self._text).split())
        span = " ".join("".join(self._span).split())
        self._heading = None
        if tag == "h2":
            self._group, self._archive = text, ""
        elif tag == "h3":
            self._archive = text
        else:
            name = span.removeprefix("(").removesuffix(")")
            entry = clean_entry(text, name, self._archive or self._group)
            if entry is not None:
                self.entries.append(entry)


def parse_taxonomy_page(content: str) -> list[TaxonomyEntry]:
    """Parse the taxonomy page; raises ``ArxivUnavailable`` when it does not look like the taxonomy."""
    parser = _TaxonomyParser()
    parser.feed(content)
    parser.close()
    entries = list({entry.code: entry for entry in parser.entries}.values())
    if len(entries) < MIN_ENTRIES:
        raise ArxivUnavailable("The arXiv category page could not be read.")
    return entries


def fetch_taxonomy_page(*, client: httpx.Client | None = None) -> str:
    """Download the taxonomy page once; any failure is reported as ``ArxivUnavailable``."""
    process_rate_limiter.wait()
    owned = client is None
    http = client or httpx.Client(headers={"User-Agent": "arxiv_scrubber/0.1.4"}, timeout=15.0, follow_redirects=True)
    try:
        response = http.get(TAXONOMY_URL)
    except httpx.RequestError as error:
        raise ArxivUnavailable("arXiv request failed; please retry.") from error
    finally:
        if owned:
            http.close()
    if response.is_error:
        raise ArxivUnavailable(f"arXiv responded with status {response.status_code}.")
    if len(response.content) > MAX_PAGE_BYTES:
        raise ArxivUnavailable("The arXiv category page is unexpectedly large.")
    return response.text
