"""Overview page, home page rule, lists behind counters and the nav items (AC-01, AC-02, AC-04, AC-13, AC-14)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import AIConnection, Announcement, ProfileTopic
from tests.services.test_overview import STAMP, _announcement, _claim, _paper, _screening, _verdict

from .web_helpers import add_working_connection

LIST_URLS = ("/overview/list/related_all", "/overview/list/supports", "/overview/list/nothing")
PRIVATE = ("Title 2603.0001", "quoted passage", "Quantum claim")


def _topic(session: Session) -> None:
    session.add(ProfileTopic(kind="topic", text="Dark matter halos", created_at=STAMP, updated_at=STAMP))


def _finish_onboarding(sessions: sessionmaker[Session]) -> None:
    add_working_connection(sessions)
    with sessions.begin() as session:
        _topic(session)
        _announcement(session, "2026-03-02")


def _add_findings(sessions: sessionmaker[Session]) -> int:
    with sessions.begin() as session:
        day = session.scalars(select(Announcement.id)).one()
        paper = _paper(session, "2603.0001")
        _screening(session, paper, announcement_id=day)
        _verdict(session, paper, _claim(session, "Quantum claim"), "supports")
        return paper.id


def test_home_shows_the_overview_card_when_onboarding_is_finished(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)
    paper_id = _add_findings(sessions)

    response = signed_in.get("/")

    assert response.status_code == 200
    page = response.text
    assert "Still to do" not in page
    for expected in ("Dark matter halos", "api.example.test", "reading", "judging", "Next run"):
        assert expected in page
    assert 'href="/digest/2026-03-02"' in page
    assert f'href="/papers/{paper_id}"' in page
    assert "Title 2603.0001" in page
    assert "1 research claim" in page
    assert "Spend today" in page
    assert 'href="/overview/list/supports"' in page


def test_card_shows_the_call_count_when_no_connection_costs_money(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)
    with sessions.begin() as session:
        session.execute(update(AIConnection).values(cost_class="free"))

    page = signed_in.get("/").text

    assert "Spend today" not in page
    assert "0 model calls today" in page
    assert "not priced" in page


def test_card_lists_what_needs_attention(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _finish_onboarding(sessions)
    with sessions.begin() as session:
        _claim(session, "Unjudged claim")

    page = signed_in.get("/overview").text

    assert "No verdict yet for the claim" in page
    assert "Unjudged claim" in page


def test_unfinished_onboarding_keeps_the_steps_on_home_and_the_card_in_the_menu(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    home = signed_in.get("/")
    assert home.status_code == 200
    assert "Build your research profile" in home.text
    assert "Still to do" in home.text
    assert "Run the initial review" in home.text

    card = signed_in.get("/overview")
    assert card.status_code == 200
    assert "Still to do" in card.text
    assert "Run the initial review" in card.text


def test_a_ready_digest_ends_the_review_step_but_a_missing_connection_stays_listed(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _topic(session)
        _announcement(session, "2026-03-02")

    page = signed_in.get("/").text

    assert "Still to do" in page
    assert "Run the initial review" not in page
    assert "no working connection" in page


def test_nav_has_overview_and_analytics_on_every_page_with_the_current_one_marked(signed_in: TestClient) -> None:
    for path in ("/profile", "/claims", "/overview"):
        page = signed_in.get(path).text
        assert 'href="/overview"' in page
        assert 'href="/analytics"' in page
    assert 'href="/overview" aria-current="page"' in signed_in.get("/overview").text
    assert 'href="/overview" aria-current="page"' not in signed_in.get("/claims").text


def test_counter_opens_the_list_of_papers_behind_it(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _finish_onboarding(sessions)
    paper_id = _add_findings(sessions)

    related = signed_in.get("/overview/list/related_all")
    verdicts = signed_in.get("/overview/list/supports")

    assert related.status_code == verdicts.status_code == 200
    assert "Title 2603.0001" in related.text
    assert "2026-03-02" in related.text
    assert "Directly related" in related.text
    assert "Topic 80/100" in related.text
    assert f'href="/papers/{paper_id}"' in verdicts.text
    assert "Quantum claim" in verdicts.text
    assert "a quoted passage" in verdicts.text


def test_a_zero_counter_is_not_a_link(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _finish_onboarding(sessions)

    page = signed_in.get("/overview").text

    assert 'href="/overview/list/' not in page


def test_unknown_counter_key_is_not_found_and_a_bad_filter_is_rejected(signed_in: TestClient) -> None:
    unknown = signed_in.get("/overview/list/nothing")
    assert unknown.status_code == 404
    assert signed_in.get("/overview/list/supports?period_start=2026-03-05&period_end=2026-03-01").status_code == 400


def test_a_visitor_is_sent_to_sign_in_and_sees_nothing(account: TestClient, sessions: sessionmaker[Session]) -> None:
    _finish_onboarding(sessions)
    _add_findings(sessions)

    for path in ("/", "/overview", *LIST_URLS):
        response = account.get(path)
        assert response.status_code == 303
        assert response.headers["location"].startswith("/signin")
        assert not any(text in response.text for text in PRIVATE)
