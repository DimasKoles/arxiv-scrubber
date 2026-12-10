"""Analytics page: data tables, filters, empty states and access (AC-06…AC-09, AC-14)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Announcement, ProfileCategory, ProfileTopic
from tests.services.test_overview import STAMP, _announcement, _claim, _paper, _screening, _verdict

EMPTY_TEXT = "There are no papers for this filter yet"
PERIOD_ORDER = "The start of the period must not be after its end."
PERIOD_FUTURE = "The period must not lie in the future."


def _day(session: Session, day: str) -> int:
    found = session.scalar(select(Announcement.id).where(Announcement.announce_date == day))
    return found if found is not None else _announcement(session, day)


def _seed_field(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        session.add_all(ProfileCategory(category=code, created_at=STAMP) for code in ("cs.AI", "cs.LG"))
        session.add(ProfileTopic(kind="method", text="Kalman filter", created_at=STAMP, updated_at=STAMP))
        both = _paper(session, "2603.0001", categories='["cs.AI","cs.LG"]')
        _screening(session, both, announcement_id=_day(session, "2026-03-02"), group="direct")
        quiet = _paper(session, "2603.0002", categories='["cs.AI"]')
        _screening(session, quiet, announcement_id=_day(session, "2026-03-02"), group="none")
        method = _paper(session, "2603.0003", categories='["cs.LG"]')
        row = _screening(session, method, announcement_id=_day(session, "2026-03-09"), group="other")
        row.matched_method = "Kalman filter"
        row.reason = "Develops the filter"
        old = _paper(session, "2603.0004", categories='["cs.LG"]')
        _screening(
            session, old, announcement_id=_day(session, "2026-03-09"), group="other"
        ).reason = "Older method work"


def _seed_claim(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        claim = _claim(session, "Dark energy evolves")
        for number, kind in enumerate(["supports", "contradicts", "extends"]):
            paper = _paper(session, f"2603.01{number:02d}")
            _screening(session, paper, announcement_id=_day(session, "2026-03-03"), status="analysed")
            _verdict(session, paper, claim, kind)


def test_visitor_is_sent_to_sign_in_and_sees_no_data(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed_field(sessions)
    _seed_claim(sessions)
    signed_in.cookies.clear()

    for path in ("/analytics", "/analytics/body", "/analytics?period_start=2026-03-01"):
        response = signed_in.get(path)

        assert response.status_code == 303
        assert response.headers["location"].startswith("/signin")
        assert "Title 2603" not in response.text
        assert "Dark energy" not in response.text


def test_analytics_shows_the_field_flow_per_day_and_category_with_linked_numbers(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)

    page = signed_in.get("/analytics")

    assert page.status_code == 200
    assert "<table" in page.text and "Screened" in page.text and "Directly related" in page.text
    assert "Related otherwise" in page.text
    assert "2026-03-02 · cs.LG" in page.text
    # 2026-03-02: two screened papers, one directly related; each number links to its list.
    assert 'href="/overview/list/screened?period_start=2026-03-02&amp;period_end=2026-03-02">2</a>' in page.text
    assert 'href="/overview/list/related_all?period_start=2026-03-02&amp;period_end=2026-03-02">1</a>' in page.text
    assert "category=cs.LG" in page.text
    assert "Categories that bring the most directly related papers" in page.text
    assert EMPTY_TEXT not in page.text.split('id="claims"')[0]


def test_related_otherwise_papers_are_grouped_by_method_with_their_reasons(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)

    page = signed_in.get("/analytics")

    methods = page.text.split('id="methods"')[1].split('id="claims"')[0]
    assert "Kalman filter" in methods and "Develops the filter" in methods
    assert "Method not recorded" in methods and "Older method work" in methods
    assert methods.index("Kalman filter") < methods.index("Method not recorded")


def test_claims_show_findings_over_time_and_the_most_recent_papers(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_claim(sessions)

    page = signed_in.get("/analytics")

    claims = page.text.split('id="claims"')[1]
    assert "Dark energy evolves" in claims
    assert "Supports" in claims and "Contradicts" in claims and "Extends" in claims
    assert "/overview/list/supports?" in claims and "claim_id=" in claims
    assert "Most recent papers" in claims and "Title 2603.0100" in claims and "/papers/" in claims


def test_filter_limits_the_tables_and_is_kept_in_the_form(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)

    page = signed_in.get("/analytics?period_start=2026-03-05&category=cs.LG")

    assert "2026-03-09" in page.text and "2026-03-02 ·" not in page.text
    assert 'name="period_start" type="date" max=' in page.text and 'value="2026-03-05"' in page.text
    assert '<option value="cs.LG" selected>' in page.text


def test_start_after_end_keeps_the_previous_period_and_explains(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)
    previous = "prev_period_start=2026-03-09&prev_period_end=2026-03-10"

    for path in ("/analytics", "/analytics/body"):
        response = signed_in.get(f"{path}?period_start=2026-03-20&period_end=2026-03-01&{previous}")

        assert response.status_code == 200
        assert PERIOD_ORDER in response.text
        assert "2026-03-09" in response.text and "2026-03-02 ·" not in response.text
        assert 'value="2026-03-09"' in response.text and 'value="2026-03-20"' not in response.text


def test_future_period_keeps_the_previous_period_and_explains(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_field(sessions)

    response = signed_in.get("/analytics/body?period_start=2999-01-01&prev_period_end=2026-03-05")

    assert PERIOD_FUTURE in response.text
    assert "2026-03-02" in response.text and "2026-03-09 ·" not in response.text


def test_body_fragment_is_swapped_by_the_filter_form_and_is_not_a_full_page(signed_in: TestClient) -> None:
    page = signed_in.get("/analytics")
    body = signed_in.get("/analytics/body")

    assert 'hx-get="/analytics/body"' in page.text and 'action="/analytics"' in page.text
    assert body.status_code == 200 and "<html" not in body.text and 'id="analytics-body"' in body.text


def test_every_empty_view_says_how_to_get_papers_instead_of_showing_an_empty_chart(signed_in: TestClient) -> None:
    page = signed_in.get("/analytics")

    assert page.text.count(EMPTY_TEXT) == 5
    assert "<table" not in page.text.split('id="field-flow"')[1]
    assert "wait for the next announcement" in page.text.lower()
    assert 'href="/review/start"' in page.text


def test_a_filter_matching_nothing_shows_the_empty_text(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed_field(sessions)
    _seed_claim(sessions)

    page = signed_in.get("/analytics?category=cs.CV")

    assert page.text.count(EMPTY_TEXT) >= 3
    assert "<table" not in page.text.split('id="field-flow"')[1].split('id="methods"')[0]
