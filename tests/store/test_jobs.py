"""Tests for durable background-job storage."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import claim_next, complete, enqueue, fail, pause, reclaim_interrupted
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Job, JobEvent, SpendEntry
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.actions import action_context, open_action

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    return session_factory(make_engine(tmp_path / DATABASE_FILENAME))


def _action_job(session: Session, *, type: str = "search") -> Job:
    action = open_action(session, "period_search", "button", ("search", 1), now=NOW)
    with action_context(action.id):
        job = enqueue(session, type, {}, run_at=NOW)
    assert job is not None
    return job


def test_enqueue_deduplicates_unfinished_jobs(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        first = enqueue(session, "search", {"query": "cmb"}, idempotency_key="search:1", run_at=NOW)
        duplicate = enqueue(session, "search", {"query": "cmb"}, idempotency_key="search:1", run_at=NOW)

    assert first is not None
    assert duplicate is None


def test_claims_oldest_due_job_and_completes_it(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        later = enqueue(session, "search", {}, run_at=NOW - timedelta(minutes=1))
        earlier = enqueue(session, "screen", {}, run_at=NOW - timedelta(minutes=2))
        claimed = claim_next(session, NOW)
        assert claimed is earlier
        assert later is not None
        complete(session, claimed)

    with sessions() as session:
        jobs = session.scalars(select(Job).order_by(Job.id)).all()
    assert [(job.status, job.attempts, job.locked_at, job.finished_at is not None) for job in jobs] == [
        ("queued", 0, None, False),
        ("done", 1, "2026-01-01T12:00:00Z", True),
    ]


def test_job_events_record_transitions_without_error_text(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = _action_job(session)
        assert claim_next(session, NOW) is job
        fail(session, job, "provider echoed the research claim", NOW)
        assert claim_next(session, NOW + timedelta(minutes=2)) is job
        pause(session, job, NOW + timedelta(hours=1), "limit_reached", now=NOW)
        assert claim_next(session, NOW + timedelta(hours=1)) is job
        complete(session, job)

    with sessions() as session:
        events = session.scalars(select(JobEvent).order_by(JobEvent.id)).all()
    assert [(event.kind, event.reason_key, event.attempt) for event in events] == [
        ("started", None, 1),
        ("retried", "job_error", 1),
        ("started", None, 2),
        ("paused", "limit_reached", 2),
        ("resumed", "limit_reached", 2),
        ("finished", None, 2),
    ]
    assert all("research claim" not in (event.reason_key or "") for event in events)


def test_terminal_failure_records_a_safe_reason_key(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = _action_job(session)
        job.max_attempts = 1
        assert claim_next(session, NOW) is job
        fail(session, job, "provider echoed the research claim", NOW)

    with sessions() as session:
        events = session.scalars(select(JobEvent).order_by(JobEvent.id)).all()
    assert [(event.kind, event.reason_key) for event in events] == [("started", None), ("failed", "job_error")]


def test_interrupted_jobs_record_events_and_mark_reservations(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = _action_job(session)
        assert claim_next(session, NOW) is job
        session.add(
            SpendEntry(
                day="2026-01-01",
                stage="judge",
                job_id=job.id,
                review_id=None,
                connection_id=None,
                action_id=job.action_id,
                attempt_kind=None,
                provider_url=None,
                connection_label=None,
                duration_ms=None,
                outcome=None,
                provider_status=None,
                composition=None,
                model="model",
                cost_class="priced",
                reserved_micros=25,
                actual_micros=None,
                input_tokens=None,
                output_tokens=None,
                status="reserved",
                created_at="2026-01-01T12:00:00Z",
                settled_at=None,
            )
        )
        assert reclaim_interrupted(session, NOW) == [job.id]

    with sessions() as session:
        events = session.scalars(select(JobEvent).order_by(JobEvent.id)).all()
        entry = session.scalar(select(SpendEntry))
    assert [event.kind for event in events] == ["started", "interrupted"]
    assert entry is not None
    assert (entry.status, entry.outcome) == ("released", "interrupted")


def test_stale_claim_records_interruption_then_resume(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = _action_job(session)
        assert claim_next(session, NOW) is job
        assert claim_next(session, NOW + timedelta(minutes=31)) is job

    with sessions() as session:
        events = session.scalars(select(JobEvent).order_by(JobEvent.id)).all()
    assert [(event.kind, event.attempt) for event in events] == [
        ("started", 1),
        ("interrupted", 1),
        ("resumed", 2),
    ]


def test_startup_reclaim_records_interruption_then_resume(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = _action_job(session)
        assert claim_next(session, NOW) is job
        assert reclaim_interrupted(session, NOW + timedelta(minutes=1)) == [job.id]
        assert claim_next(session, NOW + timedelta(minutes=1)) is job

    with sessions() as session:
        events = session.scalars(select(JobEvent).order_by(JobEvent.id)).all()
    assert [(event.kind, event.attempt) for event in events] == [
        ("started", 1),
        ("interrupted", 1),
        ("resumed", 2),
    ]


def test_system_jobs_do_not_write_events(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW)
        assert job is not None
        assert claim_next(session, NOW) is job
        complete(session, job)

    with sessions() as session:
        assert session.scalars(select(JobEvent)).all() == []


def test_fail_retries_with_capped_backoff_then_dead_letters(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW)
        assert job is not None
        assert claim_next(session, NOW) is job
        fail(session, job, "arXiv unavailable", NOW)

        assert job.status == "queued"
        assert job.last_error == "arXiv unavailable"
        assert job.next_run_at == "2026-01-01T12:02:00Z"

        job.max_attempts = 2
        assert claim_next(session, NOW + timedelta(minutes=2)) is job
        fail(session, job, "still unavailable", NOW + timedelta(minutes=2))

    assert job.status == "failed"
    assert job.finished_at == "2026-01-01T12:02:00Z"
    assert job.locked_at is None


def test_complete_after_a_retry_clears_the_last_error(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW)
        assert job is not None
        assert claim_next(session, NOW) is job
        fail(session, job, "arXiv unavailable", NOW)
        assert job.last_error == "arXiv unavailable"

        retry_at = NOW + timedelta(minutes=2)
        assert claim_next(session, retry_at) is job
        complete(session, job)

    assert job.status == "done"
    assert job.last_error is None


def test_claim_reclaims_a_stale_lock(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW)
        assert job is not None
        assert claim_next(session, NOW) is job
        session.add(
            SpendEntry(
                day="2026-01-01",
                stage="judge",
                job_id=job.id,
                review_id=None,
                connection_id=None,
                model="model",
                cost_class="priced",
                reserved_micros=25,
                actual_micros=None,
                input_tokens=None,
                output_tokens=None,
                status="reserved",
                created_at="2026-01-01T12:00:00Z",
                settled_at=None,
            )
        )
        reclaimed = claim_next(session, NOW + timedelta(minutes=31))

    assert reclaimed is job
    assert job.status == "running"
    assert job.attempts == 2
    assert job.locked_at == "2026-01-01T12:31:00Z"
    assert session.scalar(select(SpendEntry.status)) == "released"


def test_pause_requeues_without_counting_an_attempt_and_claim_clears_the_reason(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    resume_at = NOW + timedelta(hours=1)
    with sessions.begin() as session:
        job = enqueue(session, "screen", {}, run_at=NOW)
        assert job is not None
        assert claim_next(session, NOW) is job
        pause(session, job, resume_at, "limit_reached", now=NOW)
        assert (job.status, job.attempts, job.locked_at, job.paused_reason, job.next_run_at) == (
            "queued",
            0,
            None,
            "limit_reached",
            "2026-01-01T13:00:00Z",
        )
        assert claim_next(session, resume_at) is job

    assert (job.status, job.attempts, job.paused_reason) == ("running", 1, None)
