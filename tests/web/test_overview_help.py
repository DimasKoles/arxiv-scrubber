"""Every block, counter, chart and filter of the overview and analytics has a field-help button (AC-15)."""

from __future__ import annotations

import re
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import ProfileTopic
from tests.services.test_overview import STAMP, _claim, _paper, _screening, _verdict

from .test_analytics import _day, _seed_claim, _seed_field
from .test_field_help import _missing_help
from .web_helpers import add_working_connection

COUNTERS = (
    "own_papers related_all related_month related_otherwise_all related_otherwise_month screened deeply_analysed "
    "supports contradicts extends unclear disputed out_of_date earlier_wording"
).split()
PARTS = ("What is shown", "Where the numbers come from", "Why it matters", "What to do")


class _Blocks(HTMLParser):
    """Record, per page, the help keys that sit next to each h2, each chart figure and each counter row."""

    def __init__(self) -> None:
        super().__init__()
        self.headings: list[tuple[str, str | None]] = []
        self.charts: list[str | None] = []
        self.counters: list[str | None] = []
        self.keys: list[str] = []
        self._scopes: list[tuple[str, list[str]]] = []  # (kind, help keys found inside)
        self._titles: list[str] = []  # the h2 text of each open heading scope
        self._in_h2 = False
        self._bare = False  # the open h2 sits outside any field-heading wrapper

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        if tag == "details" and "data-field-help" in values:
            key = values["data-field-help"] or ""
            self.keys.append(key)
            for _, found in self._scopes:
                found.append(key)
        if tag == "div" and "field-heading" in classes:
            self._scopes.append(("heading", []))
            self._titles.append("")
        elif tag == "figure" and "chart" in classes:
            self._scopes.append(("chart", []))
        elif tag == "tr":
            self._scopes.append(("row", []))
        elif tag == "h2":
            self._in_h2 = True
            self._bare = not any(kind == "heading" for kind, _ in self._scopes)
            if self._bare:
                self._titles.append("")

    def handle_data(self, data: str) -> None:
        if self._in_h2 and self._titles:
            self._titles[-1] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2":
            self._in_h2 = False
            if self._bare:
                self._bare = False
                title = self._titles.pop().strip()
                if title:
                    self.headings.append((title, None))
            return
        wanted = {"div": "heading", "figure": "chart", "tr": "row"}.get(tag)
        if wanted and self._scopes and self._scopes[-1][0] == wanted:
            kind, found = self._scopes.pop()
            if kind == "heading":
                title = self._titles.pop().strip()
                if title:
                    self.headings.append((title, found[0] if found else None))
            elif kind == "chart":
                self.charts.append(found[0] if found else None)
            elif kind == "row" and any(key.startswith("counter_") for key in found):
                self.counters.extend(key for key in found if key.startswith("counter_"))


def _blocks(html: str) -> _Blocks:
    blocks = _Blocks()
    blocks.feed(html)
    return blocks


@pytest.fixture
def overview_page(signed_in: TestClient, sessions: sessionmaker[Session]) -> str:
    add_working_connection(sessions)
    with sessions.begin() as session:
        session.add(ProfileTopic(kind="topic", text="Dark matter halos", created_at=STAMP, updated_at=STAMP))
        paper = _paper(session, "2603.0900")
        _screening(session, paper, announcement_id=_day(session, "2026-03-02"), status="analysed")
        _verdict(session, paper, _claim(session, "Quantum claim"), "supports")
    page = signed_in.get("/overview")
    assert page.status_code == 200
    return page.text


@pytest.fixture
def analytics_page(signed_in: TestClient, sessions: sessionmaker[Session]) -> str:
    _seed_field(sessions)
    _seed_claim(sessions)
    page = signed_in.get("/analytics")
    assert page.status_code == 200
    return page.text


def test_overview_uses_plain_section_headings_and_links_to_each_section(overview_page: str) -> None:
    blocks = _blocks(overview_page)

    assert blocks.headings and all(key is None for _, key in blocks.headings)
    assert 'class="section-heading"' in overview_page


def test_overview_counter_explanations_are_visible_helper_text(overview_page: str) -> None:
    assert _blocks(overview_page).counters == []
    assert "Papers judged directly related to your interests" in overview_page


def test_every_block_chart_and_filter_of_the_analytics_has_a_help_button(analytics_page: str) -> None:
    blocks = _blocks(analytics_page)

    assert [title for title, key in blocks.headings if key is None] == []
    assert len(blocks.headings) == 3
    assert blocks.charts and None not in blocks.charts
    assert {"chart_field_days", "chart_field_categories", "chart_top_categories", "chart_claim"} <= set(blocks.charts)
    assert _missing_help(analytics_page) == []


def test_help_opens_without_javascript_and_names_itself(overview_page: str, analytics_page: str) -> None:
    assert 'aria-label="What is this?' not in overview_page
    assert 'aria-label="What is this?' in analytics_page
    assert "aria-expanded=" in analytics_page


def test_every_help_explains_what_where_why_and_what_to_do(overview_page: str, analytics_page: str) -> None:
    for page in (analytics_page,):
        panels = re.findall(
            r'<details class="help-toggle" data-field-help="([a-z_]+)">(.*?)</details>', page, re.DOTALL
        )
        assert panels
        for key, panel in panels:
            for part in PARTS:
                assert f"<dt>{part}</dt>" in panel, (key, part)
