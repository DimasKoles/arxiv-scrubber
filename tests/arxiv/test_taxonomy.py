"""Parsing of arXiv's category taxonomy page, from a recorded copy."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable
from arxiv_scrubber.adapters.arxiv.taxonomy import fetch_taxonomy_page, parse_taxonomy_page
from arxiv_scrubber.domain.taxonomy import TaxonomyEntry

FIXTURE = Path(__file__).parents[1] / "fixtures" / "arxiv" / "category_taxonomy.html"
SNAPSHOT = Path(__file__).parents[2] / "src" / "arxiv_scrubber" / "data" / "arxiv_taxonomy.json"


def test_recorded_page_yields_every_category_with_its_archive_or_group() -> None:
    entries = {entry.code: entry for entry in parse_taxonomy_page(FIXTURE.read_text(encoding="utf-8"))}

    assert len(entries) == 155
    assert entries["astro-ph.CO"] == TaxonomyEntry(
        "astro-ph.CO", "Cosmology and Nongalactic Astrophysics", "Astrophysics"
    )
    assert entries["cs.AI"].group == "Computer Science"
    assert entries["stat.ME"] == TaxonomyEntry("stat.ME", "Methodology", "Statistics")
    assert entries["hep-th"].group == "High Energy Physics - Theory"
    assert entries["physics.acc-ph"].group == "Physics"


def test_bundled_snapshot_is_the_recorded_page() -> None:
    parsed = [
        {"code": entry.code, "name": entry.name, "group": entry.group}
        for entry in parse_taxonomy_page(FIXTURE.read_text(encoding="utf-8"))
    ]

    assert json.loads(SNAPSHOT.read_text(encoding="utf-8")) == parsed


def test_untrusted_page_content_is_reduced_to_validated_entries() -> None:
    page = FIXTURE.read_text(encoding="utf-8").replace(
        "<h4>cs.AI <span>(Artificial Intelligence)</span></h4>",
        "<h4>cs.AI <span>(<img src=x onerror=alert(1)>" + "A" * 400 + ")</span></h4>"
        "<h4>../etc/passwd <span>(Evil)</span></h4><h4><script>x</script> <span>(Evil)</span></h4>",
    )

    entries = {entry.code: entry for entry in parse_taxonomy_page(page)}

    assert len(entries["cs.AI"].name) <= 200
    assert not any("/" in code or "<" in code for code in entries)


def test_a_page_that_is_not_the_taxonomy_is_refused() -> None:
    with pytest.raises(ArxivUnavailable):
        parse_taxonomy_page("<html><body><h4>cs.AI <span>(Artificial Intelligence)</span></h4></body></html>")


def test_fetch_reports_http_errors_and_network_failures_as_unavailable() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    for handler in (lambda request: httpx.Response(503), failing):
        with pytest.raises(ArxivUnavailable), httpx.Client(transport=httpx.MockTransport(handler)) as client:
            fetch_taxonomy_page(client=client)


def test_fetch_returns_the_page_text() -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, text="page"))) as client:
        assert fetch_taxonomy_page(client=client) == "page"
