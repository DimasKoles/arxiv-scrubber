from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pytest

from arxiv_scrubber.adapters.arxiv import (
    ArxivHttpSource,
    ArxivUnavailable,
    RecordedArxivSource,
)
from arxiv_scrubber.adapters.arxiv.fulltext import html_to_text
from arxiv_scrubber.adapters.arxiv.ratelimit import RateLimiter
from arxiv_scrubber.adapters.arxiv.rss import parse_listing

FIXTURES = Path(__file__).parents[1] / "fixtures" / "arxiv"


def test_recorded_source_parses_a_real_rss_listing() -> None:
    source = RecordedArxivSource(FIXTURES)

    listing = source.fetch_listing("cs.AI")

    assert listing.announce_date == date(2026, 11, 26)
    assert [(item.arxiv_id, item.version, item.kind) for item in listing.items] == [
        ("2611.33160", 1, "new"),
        ("2611.33161", 1, "new"),
    ]
    assert listing.items[0].authors == ["Xipeng Qiu"]
    assert listing.items[0].categories == ["cs.AI"]
    assert listing.items[0].title == "Context Scaling: A New Frontier of AI Scaling"


def test_empty_feed_is_a_listing_without_items() -> None:
    source = RecordedArxivSource(FIXTURES)

    listing = source.fetch_listing("empty")

    assert listing.announce_date == date(2026, 11, 28)
    assert listing.items == []


def test_rss_uses_explicit_announcement_type_and_real_item_fields() -> None:
    listing = parse_listing(
        """<rss xmlns:arxiv="http://arxiv.org/schemas/atom"><channel>
        <pubDate>Fri, 23 Aug 2024 00:00:00 -0400</pubDate>
        <item><title>Cross-listed article</title>
        <description>arXiv:2408.12345v1 Announce Type: cross Abstract: Cross abstract.</description>
        <guid>oai:arXiv.org:2408.12345v1</guid><category>cs.AI</category>
        <arxiv:announce_type>cross</arxiv:announce_type></item>
        <item><title>Replaced article</title>
        <description>arXiv:2203.01250v3 Announce Type: replace-cross Abstract: Replacement abstract.</description>
        <guid>oai:arXiv.org:2203.01250v3</guid><category>math.OC</category>
        <arxiv:announce_type>replace-cross</arxiv:announce_type></item>
        </channel></rss>"""
    )

    assert [(item.arxiv_id, item.version, item.kind) for item in listing.items] == [
        ("2408.12345", 1, "cross"),
        ("2203.01250", 3, "replaced"),
    ]
    assert listing.items[0].title == "Cross-listed article"


def test_lookup_returns_missing_ids_as_none() -> None:
    source = RecordedArxivSource(FIXTURES)

    papers = source.lookup(["2611.01234", "2611.09999"])

    assert papers["2611.01234"] is not None
    assert papers["2611.01234"].version == 2  # type: ignore[union-attr]
    assert papers["2611.09999"] is None


def test_lookup_matches_a_versioned_requested_id() -> None:
    source = RecordedArxivSource(FIXTURES)

    papers = source.lookup(["2611.01234v2"])

    assert papers["2611.01234v2"] is not None


def test_lookup_ignores_an_export_api_error_entry() -> None:
    response = (
        (FIXTURES / "lookup.xml")
        .read_text()
        .replace(
            "</feed>",
            "<entry><id>http://arxiv.org/api/errors#id_list</id><title>Invalid id</title></entry></feed>",
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=response, request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)), rate_limiter=RateLimiter(minimum_interval=0)
    )

    papers = source.lookup(["2611.01234", "not-an-arxiv-id"])

    assert papers["2611.01234"] is not None
    assert papers["not-an-arxiv-id"] is None


def test_http_lookup_matches_a_versioned_requested_id() -> None:
    requests: list[httpx.Request] = []
    response = (FIXTURES / "lookup.xml").read_text()

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=response, request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)), rate_limiter=RateLimiter(minimum_interval=0)
    )

    papers = source.lookup(["2611.01234v2"])

    assert papers["2611.01234v2"] is not None
    assert requests[0].url.scheme == "https"
    assert requests[0].url.host == "export.arxiv.org"


def test_list_period_reads_the_recorded_export_response() -> None:
    source = RecordedArxivSource(FIXTURES)

    papers = list(source.list_period("astro-ph.CO", date(2026, 11, 1), date(2026, 11, 30)))

    assert [paper.arxiv_id for paper in papers] == ["2611.01234", "2611.01235", "2611.99981", "2611.99982"]


def test_html_full_text_is_preferred_over_pdf() -> None:
    source = RecordedArxivSource(FIXTURES)

    full_text = source.fetch_full_text("2611.01234", 2)

    assert full_text.source == "html"
    assert "The HTML-rendered full text." in full_text.text


def test_recorded_source_uses_pdf_text_when_html_is_not_recorded() -> None:
    source = RecordedArxivSource(FIXTURES)

    full_text = source.fetch_full_text("2611.01235", 1)

    assert full_text.source == "pdf"
    assert full_text.text.strip() == "Recorded PDF fallback text."


def test_html_not_found_falls_back_to_pdf() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.startswith("/html/"):
            return httpx.Response(404, request=request)
        return httpx.Response(200, content=b"pdf bytes", request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(minimum_interval=0),
        pdf_to_text=lambda content: f"decoded {content.decode()}",
    )

    full_text = source.fetch_full_text("2611.01234", 2)

    assert full_text.source == "pdf"
    assert full_text.text == "decoded pdf bytes"
    assert [str(request.url) for request in requests] == [
        "https://export.arxiv.org/html/2611.01234v2",
        "https://export.arxiv.org/pdf/2611.01234v2",
    ]


def test_network_failures_raise_a_plain_arxiv_unavailable_reason() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(minimum_interval=0),
    )

    with pytest.raises(ArxivUnavailable, match="arXiv request failed"):
        source.fetch_listing("astro-ph.CO")


def test_source_batches_lookup_requests_at_fifty_ids() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=(FIXTURES / "lookup.xml").read_text(), request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(minimum_interval=0),
    )
    ids = [f"2601.{index:05d}" for index in range(51)]

    result = source.lookup(ids)

    assert len(requests) == 2
    assert len(requests[0].url.params["id_list"].split(",")) == 50
    assert requests[0].url.params["max_results"] == "50"
    assert requests[1].url.params["max_results"] == "1"
    assert result[ids[-1]] is None


def test_period_listing_uses_stable_sorting_and_paging() -> None:
    requests: list[httpx.Request] = []
    first_page = _export_feed(range(200))
    final_page = _export_feed([200])

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        response = first_page if request.url.params["start"] == "0" else final_page
        return httpx.Response(200, text=response, request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(minimum_interval=0),
    )

    papers = list(source.list_period("cs.AI", date(2026, 11, 1), date(2026, 11, 30)))

    assert len(papers) == 201
    assert [request.url.params["start"] for request in requests] == ["0", "200"]
    assert requests[0].url.params["search_query"] == "cat:cs.AI AND submittedDate:[20261101000000 TO 20261130235959]"
    assert requests[0].url.params["max_results"] == "200"
    assert requests[0].url.params["sortBy"] == "submittedDate"
    assert requests[0].url.params["sortOrder"] == "ascending"
    assert requests[0].url.scheme == "https"
    assert requests[0].url.host == "export.arxiv.org"


def test_period_count_reads_the_total_without_fetching_entries() -> None:
    requests: list[httpx.Request] = []
    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        "<opensearch:totalResults>1234</opensearch:totalResults></feed>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=feed, request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        rate_limiter=RateLimiter(minimum_interval=0),
    )

    assert source.count_period("cs.AI", date(2026, 11, 1), date(2026, 11, 30)) == 1234
    assert len(requests) == 1
    assert requests[0].url.params["max_results"] == "1"
    assert requests[0].url.params["search_query"] == "cat:cs.AI AND submittedDate:[20261101000000 TO 20261130235959]"


def test_period_count_rejects_a_response_without_a_total() -> None:
    source = ArxivHttpSource(
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"/>', request=request)
            )
        ),
        rate_limiter=RateLimiter(minimum_interval=0),
    )

    with pytest.raises(ArxivUnavailable):
        source.count_period("cs.AI", date(2026, 11, 1), date(2026, 11, 30))


def test_configured_contact_sets_the_required_user_agent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == "arxiv_scrubber/2.0.0 (mailto:researcher@example.com)"
        return httpx.Response(200, text=(FIXTURES / "lookup.xml").read_text(), request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        contact_email="researcher@example.com",
        version="2.0.0",
        rate_limiter=RateLimiter(minimum_interval=0),
    )

    source.lookup(["2611.01234"])


def test_default_user_agent_is_sent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == "arxiv_scrubber/2.0.0"
        return httpx.Response(200, text=(FIXTURES / "lookup.xml").read_text(), request=request)

    source = ArxivHttpSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        version="2.0.0",
        rate_limiter=RateLimiter(minimum_interval=0),
    )

    source.lookup(["2611.01234"])


def test_latexml_text_uses_only_the_paper_and_renders_each_formula_once() -> None:
    text = html_to_text((FIXTURES / "fulltext" / "2611.31746v1.html").read_text())

    for chrome in [
        "Skip to main content",
        "Report GitHub Issue",
        "Why HTML?",
        "Contents",
        "Reading mode",
        "About / Help / Contact / Operational Status",
    ]:
        assert chrome not in text
    assert "We develop a unified stochastic framework" in text
    assert text.count(r"\tau_{gk}\propto k^{-{\gamma}}") == 1
    assert r"\displaystyle \tau_{gk}\propto k^{-{\gamma}}" not in text


def test_rate_limiter_is_shared_between_source_methods() -> None:
    clock = FakeClock()
    limiter = RateLimiter(clock=clock.now, sleep=clock.sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "rss.arxiv.org":
            return httpx.Response(200, text=(FIXTURES / "listing" / "cs.AI.xml").read_text(), request=request)
        return httpx.Response(200, text=(FIXTURES / "lookup.xml").read_text(), request=request)

    source = ArxivHttpSource(client=httpx.Client(transport=httpx.MockTransport(handler)), rate_limiter=limiter)

    source.fetch_listing("cs.AI")
    source.lookup(["2611.01234"])

    assert clock.sleeps == [3.0]


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.value += seconds


def _export_feed(indices: range | list[int]) -> str:
    entries = "".join(
        "<entry>"
        f"<id>http://arxiv.org/abs/2601.{index:05d}v1</id>"
        f"<title>Paper {index}</title>"
        f"<summary>Abstract {index}</summary>"
        "<published>2026-01-01T00:00:00Z</published>"
        "</entry>"
        for index in indices
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'
