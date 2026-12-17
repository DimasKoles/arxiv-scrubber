"""Status page (SCR-12): announcements with delay, spend, reachability, failed jobs."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from babel.support import Translations
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Announcement,
    AnnouncementPaper,
    Job,
    Paper,
    ProfileCategory,
    RoleBinding,
    RoleSwitch,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.web import status, templating
from arxiv_scrubber.web.status import _announcement_lines, format_delay
from scripts.i18n import LOCALES


@pytest.fixture
def russian_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile the catalog for this test instead of relying on generated files."""
    catalog_path = tmp_path / "messages.mo"
    with (LOCALES / "ru" / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale="ru")
    with catalog_path.open("wb") as output:
        write_mo(output, catalog)
    with catalog_path.open("rb") as source:
        translations = Translations(source)
    monkeypatch.setattr(templating, "get_translations", lambda language: translations)


@pytest.fixture(params=["ru", "uk"])
def translated_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> str:
    """Compile each required catalog for the missing-connection regression test."""
    language = str(request.param)
    catalog_path = tmp_path / "messages.mo"
    with (LOCALES / language / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale=language)
    with catalog_path.open("wb") as output:
        write_mo(output, catalog)
    with catalog_path.open("rb") as source:
        translations = Translations(source)
    monkeypatch.setattr(templating, "get_translations", lambda _: translations)
    return language


def _announcement(category: str, day: str, status: str = "ready", **fields: object) -> Announcement:
    defaults: dict[str, object] = {
        "attempts": 0,
        "last_error": None,
        "published_at": None,
        "ready_at": None,
        "created_at": f"{day}T01:00:00Z",
    }
    return Announcement(announce_date=day, category=category, status=status, **{**defaults, **fields})


def _job(status: str, error: str | None, finished_at: str, job_type: str = "analyse_paper") -> Job:
    return Job(
        type=job_type,
        payload="{}",
        idempotency_key=None,
        status=status,
        attempts=5,
        max_attempts=5,
        next_run_at=finished_at,
        locked_at=None,
        last_error=error,
        created_at=finished_at,
        finished_at=finished_at,
    )


def _spend(settled_at: str, status: str = "settled", micros: int = 410000) -> SpendEntry:
    return SpendEntry(
        day=datetime.now(UTC).date().isoformat(),
        stage="screen",
        job_id=None,
        model="m",
        reserved_micros=micros,
        actual_micros=micros if status == "settled" else None,
        status=status,
        created_at=settled_at,
        settled_at=settled_at,
    )


def _add(sessions: sessionmaker[Session], *rows: object) -> None:
    with sessions() as session:
        session.add_all(rows)
        session.commit()


def test_format_delay() -> None:
    assert format_delay("2026-11-27T21:00:00Z", "2026-11-27T22:12:30Z") == timedelta(hours=1, minutes=12)
    assert format_delay("2026-11-27T21:00:00Z", None) is None
    assert format_delay(None, "2026-11-27T22:12:30Z") is None


def test_empty_state_and_unknown_reachability(signed_in: TestClient) -> None:
    response = signed_in.get("/status")
    assert response.status_code == 200
    assert "No announcement processed yet" in response.text
    assert "arXiv: unknown" in response.text
    assert "Connect a model on the" in response.text
    assert ">Connections<" in response.text
    assert 'href="/connections"' in response.text
    assert "No failed jobs." in response.text
    assert "No jobs are waiting to retry." in response.text
    assert "Spend today 0.00 / 2.00 USD" in response.text


def test_status_uses_utc_day_for_the_ledger_and_local_day_for_switches(
    signed_in: TestClient, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: object | None = None) -> datetime:
            return datetime(2026, 1, 2, 1, tzinfo=UTC)

    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.time_zone = "America/Los_Angeles"
        session.commit()

    ledger_days: list[str] = []
    switch_days: list[str] = []
    monkeypatch.setattr(status, "datetime", FixedDatetime)
    monkeypatch.setattr(status, "committed_micros", lambda _session, day: ledger_days.append(day) or 0)
    monkeypatch.setattr(status, "free_call_count", lambda _session, day: 0)
    monkeypatch.setattr(status, "switch_lines", lambda _session, day: switch_days.append(day) or [])

    assert signed_in.get("/status").status_code == 200
    assert ledger_days == ["2026-01-02"]
    assert switch_days == ["2026-01-01"]


def test_retrying_jobs_are_shown_separately_with_a_safe_reason(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    retrying = _job("queued", "ProviderUnavailable", "2026-11-29T02:00:00Z")
    retrying.attempts = 2
    retrying.max_attempts = 5
    retrying.next_run_at = "2026-11-29T02:04:00Z"
    _add(sessions, retrying)

    text = signed_in.get("/status").text

    assert "Retrying jobs" in text
    assert "2/5" in text
    assert "Provider unavailable" in text
    assert "Sun, 29 November, 02:04" in text
    assert "No failed jobs." in text


def test_retrying_jobs_never_render_the_stored_error(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    retrying = _job("queued", "paper text: secret prompt sk-secret-key", "2026-11-29T02:00:00Z")
    retrying.attempts = 1
    retrying.max_attempts = 5
    _add(sessions, retrying)

    text = signed_in.get("/status").text

    assert "Stopped" in text
    assert "secret prompt" not in text
    assert "sk-secret-key" not in text


def test_status_lists_active_digest_work_with_category_attempt_and_elapsed_time(
    signed_in: TestClient, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: object | None = None) -> datetime:
            return datetime(2026, 11, 27, 22, 12, tzinfo=UTC)

    with sessions.begin() as session:
        announcement = _announcement("astro-ph.CO", "2026-11-27", "processing")
        session.add(announcement)
        session.flush()
        job = _job("running", None, "2026-11-27T22:00:00Z", job_type="screen")
        job.payload = json.dumps({"announcement_id": announcement.id})
        job.attempts = 1
        job.locked_at = "2026-11-27T22:00:00Z"
        job.finished_at = None
        session.add(job)

    monkeypatch.setattr(status, "datetime", FixedDatetime)
    text = signed_in.get("/status").text

    assert "Running now" in text
    assert "screen" in text
    assert "astro-ph.CO on November 27, 2026" in text
    assert "attempt 1" in text
    assert "12 min" in text


def _active_status(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch, *rows: object, sessions: sessionmaker[Session]
) -> str:
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: object | None = None) -> datetime:
            return datetime(2026, 11, 27, 22, 12, tzinfo=UTC)

    _add(sessions, *rows)
    monkeypatch.setattr(status, "datetime", FixedDatetime)
    return signed_in.get("/status").text


def _running(job_type: str, locked_at: str) -> Job:
    job = _job("running", None, locked_at, job_type=job_type)
    job.attempts, job.locked_at, job.finished_at = 1, locked_at, None
    return job


def test_a_queued_job_waiting_for_its_slot_is_not_listed_as_running(
    signed_in: TestClient, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    waiting = _job("queued", None, "2026-11-27T21:00:00Z", job_type="screen")
    waiting.next_run_at, waiting.attempts, waiting.finished_at = "2026-11-28T07:00:00Z", 0, None

    text = _active_status(signed_in, monkeypatch, waiting, sessions=sessions)

    assert "Running now" not in text


def test_a_long_job_with_recent_spend_is_not_marked_interrupted(
    signed_in: TestClient, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    long_running = _running("screen", "2026-11-27T21:40:00Z")
    quiet = _running("analyse_paper", "2026-11-27T21:40:00Z")
    with sessions.begin() as session:
        session.add_all([long_running, quiet])
        session.flush()
        progress = _spend("2026-11-27T22:10:00Z")
        progress.job_id = long_running.id
        session.add(progress)

    text = _active_status(signed_in, monkeypatch, sessions=sessions)

    assert text.count("seems interrupted") == 1
    assert "analyse paper" in text.split("seems interrupted")[0].rsplit("<li>", 1)[1]


def test_shows_latest_announcement_per_category_with_delay(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add(
        sessions,
        _announcement("astro-ph.CO", "2026-11-26"),
        _announcement(
            "astro-ph.CO", "2026-11-27", published_at="2026-11-27T21:00:00Z", ready_at="2026-11-27T22:12:00Z"
        ),
        _announcement("cs.AI", "2026-11-27", status="pending"),
    )
    text = signed_in.get("/status").text
    assert "astro-ph.CO 2026-11-27 — in 1 hr 12 min." in text
    assert "2026-11-26" not in text
    assert "cs.AI 2026-11-27 — pending" in text


def test_ready_announcement_never_shows_a_zero_delay(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _add(
        sessions,
        _announcement(
            "astro-ph.IM", "2026-11-27", published_at="2026-11-27T21:00:00Z", ready_at="2026-11-27T21:00:00Z"
        ),
    )

    page = signed_in.get("/status").text

    assert "astro-ph.IM 2026-11-27 — ready" in page
    assert "0 hr" not in page


def test_status_shows_recorded_connection_switch(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    now = datetime.now(UTC).strftime("%Y-%m-%dT12:34:00Z")
    _add(
        sessions,
        AIConnection(
            kind="api",
            preset="openrouter",
            label="Free",
            api_key="x",
            cost_class="free",
            status="working",
            created_at=now,
        ),
        AIConnection(
            kind="api",
            preset="openrouter",
            label="Backup",
            api_key="y",
            cost_class="free",
            status="working",
            created_at=now,
        ),
    )
    with sessions() as session:
        first, second = list(session.scalars(select(AIConnection).order_by(AIConnection.id)))
        session.add(
            RoleSwitch(role="judging", from_connection_id=first.id, to_connection_id=second.id, reason="quota", at=now)
        )
        session.commit()
    page = signed_in.get("/status").text
    assert "Switched connections today" in page
    assert "Paper judging switched from Free to Backup at 12:34 UTC: daily limit reached" in page


def test_status_shows_when_work_resumes_after_the_last_backup(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    now = datetime.now(UTC).strftime("%Y-%m-%dT12:34:00Z")
    resume_at = datetime.now(UTC).replace(hour=16, minute=45, second=0, microsecond=0)
    _add(
        sessions,
        AIConnection(
            kind="api",
            preset="openrouter",
            label="Limited",
            api_key="x",
            cost_class="free",
            status="working",
            unavailable_until=resume_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            created_at=now,
        ),
    )
    with sessions() as session:
        connection = session.scalar(select(AIConnection))
        assert connection is not None
        session.add(
            RoleSwitch(role="judging", from_connection_id=connection.id, to_connection_id=None, reason="quota", at=now)
        )
        session.commit()

    assert (
        "Paper judging switched from Limited: no backup left; work paused until 16:45 UTC"
        in signed_in.get("/status").text
    )


def test_status_says_to_sign_in_when_the_last_backup_is_signed_out(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    now = datetime.now(UTC).strftime("%Y-%m-%dT12:34:00Z")
    _add(
        sessions,
        AIConnection(
            kind="api",
            preset="openrouter",
            label="Signed out",
            api_key="x",
            cost_class="free",
            status="working",
            unavailable_until="9999-12-31T00:00:00Z",
            created_at=now,
        ),
    )
    with sessions() as session:
        connection = session.scalar(select(AIConnection))
        assert connection is not None
        session.add(
            RoleSwitch(
                role="judging", from_connection_id=connection.id, to_connection_id=None, reason="signed_out", at=now
            )
        )
        session.commit()

    page = signed_in.get("/status").text
    assert "Paper judging switched from Signed out: no backup left; work paused until you sign in again" in page
    assert "9999" not in page


def test_shows_when_the_latest_announcement_was_restored(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add(sessions, _announcement("astro-ph.CO", "2026-11-27", source="backfill"))

    assert "restored from arXiv search" in signed_in.get("/status").text


def test_status_lists_gaps_older_than_the_backfill_window_as_not_fetched(
    sessions: sessionmaker[Session],
) -> None:
    _add(sessions, ProfileCategory(category="astro-ph.CO", created_at="2026-11-16T00:00:00Z"))
    with sessions() as session:
        lines = _announcement_lines(session, datetime(2026, 11, 28, 6, 0, tzinfo=UTC))

    assert [(line.category, line.announce_date, line.status) for line in lines] == [
        ("astro-ph.CO", "2026-11-16", "not_fetched"),
        ("astro-ph.CO", "2026-11-17", "not_fetched"),
        ("astro-ph.CO", "2026-11-18", "not_fetched"),
        ("astro-ph.CO", "2026-11-19", "not_fetched"),
        ("astro-ph.CO", "2026-11-20", "not_fetched"),
    ]


def test_spend_today_against_budget(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _add(sessions, _spend("2026-11-29T00:00:00Z"))
    assert "Spend today 0.41 / 2.00 USD" in signed_in.get("/status").text


def test_free_only_connections_show_request_count_instead_of_money(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    free = AIConnection(
        id=1,
        kind="api",
        preset="openrouter_free",
        label="Free key",
        base_url=None,
        api_key="key",
        cost_class="free",
        status="working",
        last_error=None,
        tested_at=None,
        created_at="2026-11-29T00:00:00Z",
    )
    entry = _spend("2026-11-29T00:00:00Z", micros=0)
    entry.cost_class, entry.connection_id = "free", free.id
    _add(sessions, free, RoleBinding(role="judging", connection_id=free.id, model="m", evaluated=1), entry)

    text = signed_in.get("/status").text

    assert "Free: 1 request today." in text
    assert "Spend today" not in text and "USD" not in text


def test_arxiv_unavailable_shows_warning(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _add(sessions, _announcement("cs.AI", "2026-11-27", status="unavailable", last_error="feed timed out"))
    text = signed_in.get("/status").text
    assert "arXiv: unreachable: feed timed out" in text
    assert 'class="banner banner-warning"' in text


def test_provider_reachable_when_settled_entry_is_newest(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add(sessions, _job("failed", "provider: timeout", "2026-11-29T01:00:00Z"), _spend("2026-11-29T02:00:00Z"))
    assert "Provider: reachable" in signed_in.get("/status").text


def test_provider_unreachable_when_failure_is_newest(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _add(sessions, _spend("2026-11-29T01:00:00Z"), _job("failed", "provider: timeout", "2026-11-29T02:00:00Z"))
    text = signed_in.get("/status").text
    assert "Provider: unreachable: timeout" in text
    assert "banner-warning" in text


def test_non_provider_failure_does_not_make_provider_unreachable(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add(sessions, _spend("2026-11-29T01:00:00Z"), _job("failed", "paper text unreadable", "2026-11-29T02:00:00Z"))
    assert "Provider: reachable" in signed_in.get("/status").text


def test_failed_jobs_table_lists_type_attempts_reason_time(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add(
        sessions,
        _job("failed", "<b>boom</b>", "2026-11-29T02:00:00Z"),
        _job("done", None, "2026-11-29T03:00:00Z", job_type="embed_profile"),
    )
    text = signed_in.get("/status").text
    assert "analyse paper" in text
    assert "5×" in text
    assert "&lt;b&gt;boom&lt;/b&gt;" in text
    assert "Sun, 29 November, 02:00" in text
    assert "2026-11-29T02:00:00Z" not in text
    assert "embed_profile" not in text


def test_failed_job_reason_is_summarised_with_the_full_text_collapsed(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    error = "first line\n" + "x" * 300
    _add(sessions, _job("failed", error, "2026-11-29T02:00:00Z"))

    text = signed_in.get("/status").text

    assert "first line" in text
    assert "Show full reason" in text
    assert "<details" in text
    assert "x" * 300 not in text.split("<details", maxsplit=1)[0]
    assert "x" * 300 in text


def test_status_never_renders_the_api_key(signed_in: TestClient) -> None:
    assert "sk-secret-key" not in signed_in.get("/status").text


def test_visitor_is_redirected(client: TestClient) -> None:
    assert client.get("/status").status_code == 303


def test_status_page_says_what_a_paused_digest_waits_for(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paused = _job("queued", None, "2026-11-27T22:00:00Z", job_type="screen")
    paused.paused_reason = "limit_reached"
    _add(
        sessions,
        _announcement("cs.AI", "2026-11-27", "processing", last_error="The model limit was reached; papers wait."),
        paused,
    )

    page = signed_in.get("/status").text

    assert "1 job paused" in page
    assert "the model limit was reached" in page
    assert "resumes" in page
    assert 'action="/schedule/run-now"' in page


def test_status_offers_a_safe_spare_as_a_backup(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    now = datetime.now(UTC).strftime("%Y-%m-%dT12:34:00Z")
    _add(
        sessions,
        AIConnection(
            kind="api",
            preset="openrouter",
            label="Limited",
            api_key="x",
            cost_class="free",
            status="working",
            created_at=now,
        ),
        AIConnection(
            kind="api",
            preset="openrouter_free",
            label="Spare",
            api_key="y",
            cost_class="free",
            status="working",
            created_at=now,
        ),
    )
    with sessions() as session:
        limited, spare = list(session.scalars(select(AIConnection).order_by(AIConnection.id)))
        session.add(RoleBinding(role="judging", connection_id=limited.id, model="model", evaluated=0))
        session.add(
            RoleSwitch(role="judging", from_connection_id=limited.id, to_connection_id=None, reason="quota", at=now)
        )
        session.commit()

    page = signed_in.get("/status").text

    assert "Use Spare as backup" in page
    assert f'action="/connections/{spare.id}/roles/judging/add-suggested-backup"' in page


def test_status_page_renders_pause_reason_time_and_money_in_russian(
    signed_in: TestClient, sessions: sessionmaker[Session], russian_catalog: None
) -> None:
    paused = _job("queued", None, "2026-11-27T22:00:00Z", job_type="screen")
    paused.paused_reason = "limit_reached"
    _add(sessions, paused, _spend("2026-11-27T00:00:00Z"))

    page = signed_in.get("/status", headers={"Accept-Language": "ru"}).text

    assert "достигнут лимит модели" in page
    assert "пт, 27 ноября, 22:00" in page
    assert "Расходы сегодня 0,41 / 2,00 USD" in page


def test_status_translates_a_missing_model_connection_and_links_to_connections(
    signed_in: TestClient, sessions: sessionmaker[Session], translated_catalog: str
) -> None:
    paused = _job("queued", None, "2026-11-27T22:00:00Z", job_type="screen")
    paused.paused_reason = "model_unavailable"
    _add(
        sessions,
        _announcement(
            "astro-ph.CO",
            "2026-11-27",
            "processing",
            last_error="The judging model role has no working connection. Configure it on the Connections page.",
        ),
        paused,
    )

    page = signed_in.get("/status", headers={"Accept-Language": translated_catalog}).text

    assert "The judging model role has no working connection" not in page
    assert "subscription" not in page.casefold()
    assert 'href="/connections"' in page
    assert "resumes" not in page


def _screen_run(scheduled_for: str, started_at: str) -> Job:
    job = _job("done", None, started_at, job_type="screen")
    job.scheduled_for = scheduled_for
    job.locked_at = started_at
    return job


def test_shows_the_next_run_time_and_a_run_that_started_late(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add(
        sessions,
        _screen_run("2026-01-05T05:30:00Z", "2026-01-05T09:00:00Z"),
        _screen_run("2026-01-06T05:30:00Z", "2026-01-06T05:31:00Z"),
    )
    text = signed_in.get("/status").text
    assert "Next run: " in text
    assert "Ran late: run due" in text
    assert "2026-01-05T05:30:00Z" not in text
    assert "2026-01-06T05:30:00Z" not in text


def test_status_deduplicates_late_runs_for_the_same_schedule_slot(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _add(
        sessions,
        _screen_run("2026-01-05T05:30:00Z", "2026-01-05T09:00:00Z"),
        _screen_run("2026-01-05T05:30:00Z", "2026-01-05T09:05:00Z"),
    )

    assert signed_in.get("/status").text.count("Ran late:") == 1


def test_status_page_lists_each_paused_job_with_its_reason_and_waiting_papers(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("astro-ph.CO", "2026-11-27", "processing")
        session.add(announcement)
        session.flush()
        papers = [
            Paper(
                arxiv_id=f"2611.0000{n}",
                latest_version=1,
                title="T",
                abstract="a",
                authors="[]",
                categories="[]",
                created_at="2026-11-27T00:00:00Z",
                updated_at="2026-11-27T00:00:00Z",
            )
            for n in (1, 2)
        ]
        session.add_all(papers)
        session.flush()
        session.add_all(AnnouncementPaper(announcement_id=announcement.id, paper_id=p.id, kind="new") for p in papers)
        screen = _job("queued", None, "2026-11-27T22:00:00Z", job_type="screen")
        screen.payload = json.dumps({"announcement_id": announcement.id})
        screen.paused_reason = "limit_reached"
        signed_out = _job("queued", None, "2026-11-27T22:00:00Z", job_type="analyse_paper")
        signed_out.paused_reason = "signed_out"
        session.add_all([screen, signed_out])

    page = signed_in.get("/status").text

    assert page.count("1 job paused") == 2
    assert "2 papers of astro-ph.CO on 2026-11-27" in page
    assert "the model limit was reached" in page
    assert "the subscription sign-in expired" in page
