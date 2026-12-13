"""Live arXiv adapter and its public data types."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Protocol, cast

import httpx

from arxiv_scrubber.adapters.arxiv.ratelimit import RateLimiter, process_rate_limiter
from arxiv_scrubber.domain.arxiv_ids import parse_arxiv_id
from arxiv_scrubber.domain.errors import InvalidArxivId

_PDF_TO_TEXT_NAME = "pdf_to_text"


class ArxivUnavailable(Exception):
    """arXiv could not supply a requested response."""


@dataclass(frozen=True)
class ListingItem:
    arxiv_id: str
    version: int
    kind: Literal["new", "cross", "replaced"]
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]


@dataclass(frozen=True)
class Listing:
    announce_date: date
    items: list[ListingItem]


@dataclass(frozen=True)
class PaperMeta:
    arxiv_id: str
    version: int
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    submitted_at: datetime | None


@dataclass(frozen=True)
class FullText:
    source: Literal["html", "pdf"]
    text: str


class ArxivSource(Protocol):
    """The sole interface through which services read arXiv."""

    def fetch_listing(self, category: str) -> Listing: ...

    def lookup(self, ids: list[str]) -> dict[str, PaperMeta | None]: ...

    def list_period(self, category: str, start: date, end: date) -> Iterator[PaperMeta]: ...

    def count_period(self, category: str, start: date, end: date) -> int: ...

    def fetch_full_text(self, arxiv_id: str, version: int) -> FullText: ...


def _period_query(category: str, start: date, end: date) -> str:
    return f"cat:{category} AND submittedDate:[{start:%Y%m%d}000000 TO {end:%Y%m%d}235959]"


class ArxivHttpSource:
    """Synchronous HTTP implementation of :class:`ArxivSource`."""

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        rate_limiter: RateLimiter = process_rate_limiter,
        contact_email: str | None = None,
        version: str = "0.1.5",
        pdf_to_text: Callable[[bytes], str] | None = None,
    ) -> None:
        user_agent = f"arxiv_scrubber/{version}"
        if contact_email:
            user_agent += f" (mailto:{contact_email})"
        headers = {"User-Agent": user_agent}
        self._client = client or httpx.Client(headers=headers, timeout=30.0, follow_redirects=True)
        if client is not None:
            self._client.headers["User-Agent"] = headers["User-Agent"]
        self._rate_limiter = rate_limiter
        self._pdf_to_text = pdf_to_text

    def fetch_listing(self, category: str) -> Listing:
        from arxiv_scrubber.adapters.arxiv.rss import parse_listing

        response = self._required_get(f"https://rss.arxiv.org/rss/{category}")
        return parse_listing(response.text)

    def lookup(self, ids: list[str]) -> dict[str, PaperMeta | None]:
        from arxiv_scrubber.adapters.arxiv.export_api import parse_papers

        found: dict[str, PaperMeta | None] = {arxiv_id: None for arxiv_id in ids}
        requested_keys: dict[str, list[str]] = {}
        for arxiv_id in ids:
            try:
                canonical_id = parse_arxiv_id(arxiv_id).id
            except InvalidArxivId:
                continue
            requested_keys.setdefault(canonical_id, []).append(arxiv_id)
        for start in range(0, len(ids), 50):
            batch = ids[start : start + 50]
            response = self._required_get(
                "https://export.arxiv.org/api/query",
                params={"id_list": ",".join(batch), "max_results": len(batch)},
            )
            for paper in parse_papers(response.text):
                for requested_id in requested_keys.get(paper.arxiv_id, []):
                    found[requested_id] = paper
        return found

    def list_period(self, category: str, start: date, end: date) -> Iterator[PaperMeta]:
        from arxiv_scrubber.adapters.arxiv.export_api import parse_papers

        query = _period_query(category, start, end)
        offset = 0
        while True:
            response = self._required_get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": query,
                    "start": offset,
                    "max_results": 200,
                    "sortBy": "submittedDate",
                    "sortOrder": "ascending",
                },
            )
            papers = parse_papers(response.text)
            yield from papers
            if len(papers) < 200:
                return
            offset += len(papers)

    def count_period(self, category: str, start: date, end: date) -> int:
        from arxiv_scrubber.adapters.arxiv.export_api import parse_total

        # The live export API answers HTTP 500 to max_results=0, so ask for one entry and read the total.
        response = self._required_get(
            "https://export.arxiv.org/api/query",
            params={"search_query": _period_query(category, start, end), "start": 0, "max_results": 1},
        )
        return parse_total(response.text)

    def fetch_full_text(self, arxiv_id: str, version: int) -> FullText:
        from arxiv_scrubber.adapters.arxiv.fulltext import html_to_text

        suffix = f"{arxiv_id}v{version}"
        html = self._get(f"https://export.arxiv.org/html/{suffix}", not_found_is_none=True)
        if html is not None:
            return FullText(source="html", text=html_to_text(html.text))
        pdf = self._required_get(f"https://export.arxiv.org/pdf/{suffix}")
        return FullText(source="pdf", text=self._pdf_extractor()(pdf.content))

    def _get(
        self,
        url: str,
        *,
        params: dict[str, str | int] | None = None,
        not_found_is_none: bool = False,
    ) -> httpx.Response | None:
        self._rate_limiter.wait()
        try:
            response = self._client.get(url, params=params)
        except httpx.RequestError as error:
            raise ArxivUnavailable("arXiv request failed; please retry.") from error
        if response.status_code == 404 and not_found_is_none:
            return None
        if response.is_error:
            raise ArxivUnavailable(f"arXiv responded with status {response.status_code}.")
        return response

    def _required_get(self, url: str, *, params: dict[str, str | int] | None = None) -> httpx.Response:
        response = self._get(url, params=params)
        if response is None:
            raise ArxivUnavailable("arXiv response is unavailable.")
        return response

    def _pdf_extractor(self) -> Callable[[bytes], str]:
        if self._pdf_to_text is not None:
            return self._pdf_to_text
        try:
            module = importlib.import_module("arxiv_scrubber.adapters.text")
            return cast(Callable[[bytes], str], getattr(module, _PDF_TO_TEXT_NAME))
        except (AttributeError, ImportError) as error:
            raise ArxivUnavailable("PDF text extraction is not available.") from error
