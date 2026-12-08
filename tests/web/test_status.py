"""Status page (SCR-12): announcements with delay, spend, reachability, failed jobs."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Job,
    Paper,
    ProfileCategory,
    SpendEntry,
)
from arxiv_scrubber.web.status import _announcement_lines, format_delay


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
    assert format_delay("2026-11-27T21:00:00Z", "2026-11-27T22:12:30Z") == "1h12m"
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
    assert "Spend today 0.00 / 2.00 USD" in response.text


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
    assert "2026-11-29 02:04 UTC" in text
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
    assert "astro-ph.CO 2026-11-27 — ready in 1h12m" in text
    assert "2026-11-26" not in text
    assert "cs.AI 2026-11-27 — pending" in text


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
    assert "2026-11-29T02:00:00Z" in text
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

    assert "The model limit was reached; papers wait." in page
    assert "1 job paused" in page
    assert 'href="/connections"' in page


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
    assert "Ran late: run due 2026-01-05T05:30:00Z started 2026-01-05T09:00:00Z" in text
    assert "2026-01-06T05:30:00Z" not in text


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

    assert "2 jobs paused" in page
    assert "Waiting: 2 papers of astro-ph.CO on 2026-11-27 — the model limit was reached" in page
    assert "the subscription sign-in expired" in page
