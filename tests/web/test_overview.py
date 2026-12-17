"""Overview page, home page rule, lists behind counters and the nav items (AC-01, AC-02, AC-04, AC-13, AC-14)."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import AIConnection, Announcement, ProfileTopic, Screening
from tests.services.test_overview import STAMP, _announcement, _claim, _paper, _screening, _verdict

from .test_category_picker import compiled_catalogs  # noqa: F401 - pytest fixture imported for this module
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
    for expected in ("category", "api.example.test", "paper reading", "paper judging", "Next run"):
        assert expected in page
    assert 'href="/digest/2026-03-02"' in page
    assert f'href="/papers/{paper_id}"' in page
    assert "Title 2603.0001" in page
    assert "1 claim" in page
    assert "Spending today" in page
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


def test_overview_budget_meter_has_a_formatted_accessible_value(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)

    page = signed_in.get("/overview").text

    assert '<meter min="0"' in page
    assert 'aria-valuetext="0.00 of 2.00 USD"' in page


def test_card_lists_what_needs_attention(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _finish_onboarding(sessions)
    with sessions.begin() as session:
        _claim(session, "Unjudged claim")

    page = signed_in.get("/overview").text

    assert "No verdict yet for the claim" in page
    assert "Unjudged claim" in page


def test_overview_uses_the_empty_state_before_any_activity(signed_in: TestClient) -> None:
    page = signed_in.get("/overview").text

    assert "Your activity and findings will appear here after your initial review or digest." in page
    assert "<table" not in page


def test_overview_shows_key_stat_tiles_and_hides_the_full_counter_table_by_default(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)
    _add_findings(sessions)

    page = signed_in.get("/overview").text

    assert 'class="overview-stats"' in page
    assert "Directly related this month" in page
    assert '<details class="overview-counters"' in page


def test_overview_groups_operational_facts_into_a_dashboard(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)
    paper_id = _add_findings(sessions)

    page = signed_in.get("/overview").text

    assert 'class="overview-status-strip"' in page
    assert 'class="overview-card-grid"' in page
    assert 'class="overview-card"' in page
    assert 'class="overview-paper-list"' in page
    assert f'href="/papers/{paper_id}"' in page
    assert 'href="/digest/2026-03-02"' in page
    assert ">2026-03-02<" not in page
    assert "—" not in page


def test_overview_model_state_uses_the_same_blocker_as_the_connection_step(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)
    with sessions.begin() as session:
        session.execute(update(AIConnection).values(status="failing"))

    page = signed_in.get("/overview").text

    assert "All model roles work" not in page
    assert "Model roles need attention:" in page
    assert "paper reading" in page
    assert 'href="/connections/roles"' in _step_html(page, "connection")


@pytest.mark.usefixtures("compiled_catalogs")
def test_overview_shows_kpi_hints_only_for_zeroes_and_uses_plural_noun_labels(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)
    _add_findings(sessions)
    with sessions.begin() as session:
        session.execute(update(Screening).values(status="analysed"))

    page = signed_in.get("/overview").text

    assert "Confirmations" in page
    assert re.search(r"Confirmations</span><strong>1</strong>(?!<small)", page)
    assert "No analysed paper contradicts your claims yet." in page
    assert page.count("Appear after deep analysis.") == 1

    russian = signed_in.get("/overview", cookies={"lang": "ru"}).text

    assert "Пока ни одна проанализированная статья не противоречит утверждениям." in russian


def test_overview_says_contradictions_appear_after_analysis_when_none_has_run(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)
    with sessions.begin() as session:
        day = session.scalars(select(Announcement.id)).one()
        _screening(session, _paper(session, "2603.0001"), announcement_id=day)

    page = signed_in.get("/overview").text

    assert re.search(r"Contradictions</span><strong>0</strong><small>Appear after deep analysis\.</small>", page)


@pytest.mark.usefixtures("compiled_catalogs")
def test_overview_uses_russian_and_ukrainian_plural_forms_and_next_run_format(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    add_working_connection(sessions)
    with sessions.begin() as session:
        session.add(ProfileTopic(kind="topic", text="Dark matter halos", created_at=STAMP, updated_at=STAMP))
        session.add(ProfileTopic(kind="method", text="Simulation", created_at=STAMP, updated_at=STAMP))
        _claim(session, "Quantum claim")

    russian = signed_in.get("/overview", cookies={"lang": "ru"}).text
    ukrainian = signed_in.get("/overview", cookies={"lang": "uk"}).text

    assert "1 категория · 1 тема · 1 метод · 1 утверждение" in russian
    assert "1 категорія · 1 тема · 1 метод · 1 твердження" in ukrainian
    for page in (russian, ukrainian):
        assert "05:30:00" not in page
        assert "UTC" in page


def test_overview_places_attention_before_the_stats(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _finish_onboarding(sessions)
    with sessions.begin() as session:
        _claim(session, "Unjudged claim")

    page = signed_in.get("/overview").text

    assert 'class="overview-attention"' in page
    assert page.index('class="overview-attention"') < page.index('class="overview-status-strip"')
    assert 'href="/claims"' in page


@pytest.mark.usefixtures("compiled_catalogs")
def test_overview_uses_local_dates_and_translated_connection_states(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)

    for language in ("ru", "uk"):
        page = signed_in.get("/overview", cookies={"lang": language}).text

        assert ">working<" not in page
        assert ">2026-03-02<" not in page


def _step_html(page: str, key: str) -> str:
    """The checklist item of one step: from its heading up to the next item."""
    names = {
        "profile": "1. Research profile",
        "connection": "2. Model connection",
        "claims": "3. Research claims",
        "review": "4. Initial review",
    }
    start = page.index(names[key])
    end = page.find("</li>", start)
    return page[start:end]


def test_no_profile_makes_the_profile_the_next_step_and_blocks_the_review(signed_in: TestClient) -> None:
    for path in ("/", "/overview"):
        page = signed_in.get(path).text

        assert "Get ready for your first digest" in page
        assert "Build your research profile to tell" not in page
        profile = _step_html(page, "profile")
        assert "button button-secondary" not in profile and 'class="button"' in profile
        assert 'href="/profile"' in profile and 'href="/connections"' not in profile
        assert "button-secondary" in _step_html(page, "connection")
        review = _step_html(page, "review")
        assert "Blocked until you finish: Research profile, Model connection" in review
        assert 'href="/review/start"' not in review


def test_a_profile_without_a_connection_makes_the_connection_the_next_step(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _topic(session)

    page = signed_in.get("/").text

    assert "✓" in _step_html(page, "profile") and 'href="/profile"' not in _step_html(page, "profile")
    connection = _step_html(page, "connection")
    assert 'class="button"' in connection and 'href="/connections"' in connection
    assert "Blocked until you finish: Model connection" in _step_html(page, "review")


def test_connection_step_distinguishes_no_connection_unbound_role_and_paused_limit(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _topic(session)

    no_connection = _step_html(signed_in.get("/").text, "connection")
    assert "Connect a language model." in no_connection
    assert 'href="/connections"' in no_connection

    with sessions.begin() as session:
        session.add(
            AIConnection(
                kind="api",
                preset="openai",
                label="Unused connection",
                base_url="https://api.example.test/v1",
                api_key="key",
                cost_class="priced",
                status="working",
                last_error=None,
                tested_at=None,
                created_at=STAMP,
            )
        )

    unbound = _step_html(signed_in.get("/").text, "connection")
    assert "paper judging has no working connection" in unbound
    assert 'href="/connections/roles"' in unbound
    assert "Connect a language model." not in unbound

    add_working_connection(sessions)
    with sessions.begin() as session:
        session.execute(
            update(AIConnection)
            .where(AIConnection.label == "api.example.test")
            .values(unavailable_until="2999-01-01T00:00:00Z")
        )

    paused = _step_html(signed_in.get("/").text, "connection")
    assert "paper judging is waiting for the daily limit of api.example.test to reset" in paused
    assert 'href="/connections/roles"' in paused
    assert "Connect a language model." not in paused
    assert "waiting for limit" in signed_in.get("/overview").text


def test_a_connection_without_a_review_makes_the_initial_review_the_next_step(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    add_working_connection(sessions)
    with sessions.begin() as session:
        _topic(session)

    page = signed_in.get("/").text

    assert "✓" in _step_html(page, "profile") and "✓" in _step_html(page, "connection")
    connection = _step_html(page, "connection")
    assert "Model connection is ready." in connection
    assert "Connect a language model." not in connection
    claims = _step_html(page, "claims")
    assert "optional" in claims and 'href="/claims"' in claims and "button" not in claims
    review = _step_html(page, "review")
    assert 'class="button" href="/review/start"' in review and "Blocked" not in review


def test_a_claim_marks_the_optional_claims_step_done(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        _claim(session, "Quantum claim")

    assert "✓" in _step_html(signed_in.get("/").text, "claims")


def test_the_checklist_is_gone_once_the_first_digest_exists(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _finish_onboarding(sessions)

    for path in ("/", "/overview"):
        assert "Get ready for your first digest" not in signed_in.get(path).text


def test_a_ready_digest_ends_the_review_step_but_a_missing_connection_keeps_the_checklist(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _topic(session)
        _announcement(session, "2026-03-02")

    page = signed_in.get("/").text

    assert "Get ready for your first digest" in page
    assert "✓" in _step_html(page, "review")
    assert 'class="button" href="/connections"' in _step_html(page, "connection")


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
