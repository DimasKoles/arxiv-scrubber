"""Estimates next to start buttons and the next scheduled run (SCR-04, SCR-07; AC-11, AC-13, AC-19)."""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Announcement,
    AnnouncementPaper,
    Draft,
    Paper,
    RoleBackup,
    RoleBinding,
    Setting,
    SpendEntry,
)

from .test_ask import _ready
from .test_paper import _seed_detail

STAMP = "2026-12-17T00:00:00Z"
PAID_MODEL = "gpt-5-mini"
KINDS = ("analyse_now", "import", "draft_extraction", "run_now", "paper_question", "period_search", "initial_review")


def _connection(session: Session, preset: str, cost_class: str, label: str) -> int:
    connection = AIConnection(
        kind="api", preset=preset, label=label, api_key="key", cost_class=cost_class, status="working", created_at=STAMP
    )
    session.add(connection)
    session.flush()
    return connection.id


def _bind_paid(sessions: sessionmaker[Session], model: str = PAID_MODEL) -> None:
    with sessions.begin() as session:
        connection_id = _connection(session, "openai", "priced", "OpenAI")
        for role in ("judging", "reading", "answering"):
            session.add(RoleBinding(role=role, connection_id=connection_id, model=model, evaluated=1))


def _paper_id(sessions: sessionmaker[Session]) -> int:
    with sessions.begin() as session:
        paper = Paper(
            arxiv_id="2611.01234",
            latest_version=1,
            title="A detailed paper",
            abstract="Abstract",
            authors="[]",
            categories='["astro-ph.CO"]',
            submitted_at=STAMP,
            created_at=STAMP,
            updated_at=STAMP,
        )
        session.add(paper)
        session.flush()
        return paper.id


def _draft_id(sessions: sessionmaker[Session]) -> int:
    with sessions.begin() as session:
        draft = Draft(filename="draft.pdf", stored_path="draft.pdf", size_bytes=1, status="stored", created_at=STAMP)
        session.add(draft)
        session.flush()
        return draft.id


def _announcements(sessions: sessionmaker[Session], papers: int) -> None:
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date="2026-12-16", category="astro-ph", status="ready", attempts=0, created_at=STAMP
        )
        session.add(announcement)
        session.flush()
        for number in range(papers):
            paper = Paper(
                arxiv_id=f"2612.{number:05d}",
                latest_version=1,
                title="t",
                abstract="a",
                authors="[]",
                categories='["astro-ph.CO"]',
                submitted_at=STAMP,
                created_at=STAMP,
                updated_at=STAMP,
            )
            session.add(paper)
            session.flush()
            session.add(AnnouncementPaper(announcement_id=announcement.id, paper_id=paper.id, kind="new"))


def _text(response_text: str) -> str:
    return " ".join(response_text.split())


def test_estimates_are_private(account: TestClient) -> None:
    assert account.get("/estimates/run_now").status_code == 303


def test_unknown_kind_is_not_found_and_a_connection_test_has_no_estimate(signed_in: TestClient) -> None:
    assert signed_in.get("/estimates/nothing").status_code == 404
    assert signed_in.get("/estimates/connection_test").status_code == 404


@pytest.mark.parametrize(
    ("kind", "query"),
    [
        ("analyse_now", ""),
        ("analyse_now", "?paper_id=abc"),
        ("analyse_now", "?paper_id=999"),
        ("import", ""),
        ("import", "?count=0"),
        ("import", "?count=100000"),
        ("draft_extraction", "?draft_id=999"),
        ("period_search", "?from=2026-12-01"),
        ("period_search", "?from=2026-12-10&to=2026-12-01"),
        ("initial_review", "?from=2026-12-01&to=2999-01-01"),
        ("initial_review", "?from=nope&to=nope"),
    ],
)
def test_missing_or_bad_input_is_a_message_in_the_estimate_slot(signed_in: TestClient, kind: str, query: str) -> None:
    response = signed_in.get(f"/estimates/{kind}{query}")

    assert response.status_code == 422
    assert 'class="field-error"' in response.text


def test_paid_work_shows_calls_model_money_range_budget_and_that_it_is_an_estimate(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _bind_paid(sessions)

    text = _text(signed_in.get("/estimates/import?count=10").text)

    assert "≈ 10 identifiers" in text
    assert f"10 calls {PAID_MODEL} via OpenAI" in text
    assert "USD" in text and "–" in text
    assert "from the daily budget" in text
    assert "estimate from the price list" in text


def test_every_start_kind_answers_with_an_estimate(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _bind_paid(sessions)
    paper_id, draft_id = _paper_id(sessions), _draft_id(sessions)
    queries = {
        "analyse_now": f"?paper_id={paper_id}",
        "import": "?count=3",
        "draft_extraction": f"?draft_id={draft_id}",
        "run_now": "",
        "paper_question": "",
        "period_search": "?from=2026-11-01&to=2026-11-30",
        "initial_review": "?from=2026-11-01&to=2026-11-30",
    }
    assert set(queries) == set(KINDS)

    for kind, query in queries.items():
        response = signed_in.get(f"/estimates/{kind}{query}")
        assert response.status_code == 200, kind
        assert 'data-estimate-kind="' + kind + '"' in response.text


def test_the_question_estimate_draws_from_the_question_limit(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _bind_paid(sessions)

    text = _text(signed_in.get("/estimates/paper_question").text)

    assert "≈ 1 question" in text
    assert "from the question limit" in text


def test_a_period_estimate_uses_recent_announcements_and_says_when_there_is_no_history(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _bind_paid(sessions)
    query = "?from=2026-12-07&to=2026-12-11"

    assert "no history yet" in _text(signed_in.get(f"/estimates/period_search{query}").text)

    _announcements(sessions, 20)
    text = _text(signed_in.get(f"/estimates/period_search{query}").text)

    assert "≈ 100 papers" in text


def test_a_price_that_is_not_known_yet_is_said_so(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _bind_paid(sessions, model="model-without-a-price")

    text = _text(signed_in.get("/estimates/paper_question").text)

    assert "price not known yet" in text
    assert "USD" not in text


def test_a_free_connection_shows_quota_counts_and_a_paid_backup_widens_the_upper_end(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        free = _connection(session, "openrouter_free", "free", "Free")
        paid = _connection(session, "openai", "priced", "OpenAI")
        session.add(RoleBinding(role="reading", connection_id=free, model="vendor/free:free", evaluated=1))
        session.add(RoleBackup(role="reading", position=1, connection_id=paid, model=PAID_MODEL, allow_paid=1))

    text = _text(signed_in.get("/estimates/import?count=10").text)

    assert "10 calls vendor/free:free via Free (counts against its daily limit, 50 left)" in text
    assert f"backup: 10 calls {PAID_MODEL} via OpenAI" in text
    assert "0.00–" in text


def test_free_only_work_names_no_money_and_no_budget(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        free = _connection(session, "openrouter_free", "free", "Free")
        session.add(RoleBinding(role="answering", connection_id=free, model="vendor/free:free", evaluated=1))

    text = _text(signed_in.get("/estimates/paper_question").text)

    assert "no money" in text
    assert "budget" not in text and "limit:" not in text and "USD" not in text


def test_a_budget_smaller_than_the_upper_end_warns_how_much_is_likely_done(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _bind_paid(sessions)
    with sessions.begin() as session:
        setting = session.get(Setting, 1)
        assert setting is not None
        setting.daily_budget_micros = 100_000
        session.add(
            SpendEntry(
                day=datetime.now(UTC).date().isoformat(),
                stage="analyse",
                model=PAID_MODEL,
                cost_class="priced",
                reserved_micros=0,
                actual_micros=40_000,
                status="settled",
                created_at=STAMP,
            )
        )

    response = signed_in.get("/estimates/import?count=100")

    assert 'class="banner banner-warning"' in response.text
    text = _text(response.text)
    assert "Only 0.06 USD is left in this budget" in text
    assert "will stop when it runs out" in text and "is likely to be done" in text


def test_a_free_quota_smaller_than_the_calls_warns(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        free = _connection(session, "openrouter_free", "free", "Free")
        session.add(RoleBinding(role="reading", connection_id=free, model="vendor/free:free", evaluated=1))

    text = _text(signed_in.get("/estimates/import?count=200").text)

    assert "A daily limit may run out" in text
    assert "about 25% is likely to be done" in text


def test_an_estimate_writes_nothing(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _bind_paid(sessions)

    def count() -> int:
        with sessions() as session:
            return session.scalar(select(func.count()).select_from(SpendEntry)) or 0

    before = count()
    assert signed_in.get("/estimates/import?count=5").status_code == 200
    assert count() == before


def test_the_estimate_fragment_is_fast_on_a_busy_dataset(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _bind_paid(sessions)
    _announcements(sessions, 300)

    started = time.perf_counter()
    response = signed_in.get("/estimates/run_now")

    assert response.status_code == 200
    assert time.perf_counter() - started < 0.5


def test_every_start_screen_has_an_estimate_slot(
    signed_in: TestClient, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    _ready(monkeypatch)
    _bind_paid(sessions)
    paper_id, _ = _seed_detail(sessions, stale_reason="new_version")
    draft_id = _draft_id(sessions)
    pages = {
        "/imports/new": "/estimates/import",
        "/search": "/estimates/period_search",
        "/review/start": "/estimates/initial_review",
        "/schedule": "/estimates/run_now",
        "/ask": "/estimates/paper_question",
        f"/papers/{paper_id}": f"/estimates/analyse_now?paper_id={paper_id}",
        f"/drafts/{draft_id}": f"/estimates/draft_extraction?draft_id={draft_id}",
    }
    for page, source in pages.items():
        html = signed_in.get(page).text
        assert f'hx-get="{source}' in html, page
        assert "data-estimate-slot" in html and "estimating…" in html, page


def test_the_status_and_schedule_pages_show_the_next_run_estimate_without_a_confirmation(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _bind_paid(sessions)
    _announcements(sessions, 40)

    for page in ("/status", "/schedule"):
        text = _text(signed_in.get(page).text)
        assert "≈ 40 papers" in text, page
        assert "estimate based on recent announcements" in text, page
        assert "never asks for confirmation" in text, page
    preview = signed_in.get("/schedule/next-run", params={"run_times[]": "05:30", "time_zone": "UTC"})
    assert "Next planned run:" in preview.text
    assert "estimate based on recent announcements" in preview.text


def test_the_next_run_estimate_without_history_says_so(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _bind_paid(sessions)

    assert "no history yet" in _text(signed_in.get("/status").text)
