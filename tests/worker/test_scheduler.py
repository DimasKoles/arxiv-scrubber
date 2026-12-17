"""Tests for worker scheduling and execution."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.embed import LazyEmbedder, lazy
from arxiv_scrubber.adapters.llm.client import OpenAICompatibleChat
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import claim_next, complete, enqueue
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Action, Job, JobEvent, Setting, SigninAttempt, SpendEntry
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.actions import current_action, open_action
from arxiv_scrubber.services.budget import committed_micros, reserve
from arxiv_scrubber.worker import main
from arxiv_scrubber.worker.registry import HANDLERS, Deps, housekeeping
from arxiv_scrubber.worker.scheduler import tick

NOW = datetime(2026, 1, 1, 12, 15, tzinfo=UTC)


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    return session_factory(make_engine(tmp_path / DATABASE_FILENAME))


def test_scheduler_enqueues_each_poll_slot_once_and_daily_housekeeping(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        tick(session, NOW)
        first_poll = session.scalar(select(Job).where(Job.type == "poll_announcements"))
        assert first_poll is not None
        complete(session, first_poll)
        tick(session, NOW + timedelta(minutes=14))
        tick(session, NOW + timedelta(minutes=15))

    with sessions() as session:
        jobs = session.scalars(select(Job).order_by(Job.id)).all()
    assert [(job.type, job.idempotency_key) for job in jobs] == [
        ("poll_announcements", "poll:2026-01-01T12:00"),
        ("housekeeping", "housekeeping:2026-01-01"),
        ("poll_announcements", "poll:2026-01-01T12:30"),
    ]


def test_announcement_handlers_are_registered() -> None:
    assert {"poll_announcements", "ingest_announcement", "search"} <= HANDLERS.keys()


def test_housekeeping_removes_expired_rows(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.add_all(
            [
                SigninAttempt(id=1, attempted_at="2025-12-31T12:14:59Z", success=0),
                SigninAttempt(id=2, attempted_at="2025-12-31T12:15:00Z", success=0),
            ]
        )
        stale = enqueue(session, "search", {}, run_at=NOW - timedelta(days=31))
        current = enqueue(session, "screen", {}, run_at=NOW)
        assert stale is not None and current is not None
        stale.status = "done"
        stale.finished_at = "2025-12-02T12:14:59Z"
        current.status = "done"
        current.finished_at = "2025-12-03T12:15:00Z"
        action = open_action(session, "period_search", "button", ("search", 1), now=NOW)
        old_action = open_action(session, "period_search", "button", ("search", 2), now=NOW - timedelta(days=91))
        session.add(
            SpendEntry(
                day="2025-10-02",
                stage="search",
                job_id=None,
                review_id=None,
                connection_id=None,
                action_id=old_action.id,
                attempt_kind=None,
                provider_url=None,
                connection_label=None,
                duration_ms=None,
                outcome="ok",
                provider_status=None,
                composition=None,
                model="model",
                cost_class="priced",
                reserved_micros=1,
                actual_micros=1,
                input_tokens=None,
                output_tokens=None,
                status="settled",
                created_at="2025-10-02T12:15:00Z",
                settled_at="2025-10-02T12:15:00Z",
            )
        )
        session.add_all(
            [
                JobEvent(
                    action_id=action.id,
                    job_id=None,
                    job_type="search",
                    kind="finished",
                    reason_key=None,
                    attempt=1,
                    at="2025-10-03T12:14:59Z",
                ),
                JobEvent(
                    action_id=action.id,
                    job_id=None,
                    job_type="search",
                    kind="finished",
                    reason_key=None,
                    attempt=1,
                    at="2025-10-03T12:15:00Z",
                ),
            ]
        )
        job = enqueue(session, "housekeeping", {}, run_at=NOW)
        assert job is not None
        housekeeping(session, job, Deps(arxiv=None, llm=None, embedder=None, clock=lambda: NOW))

    with sessions() as session:
        assert session.scalars(select(SigninAttempt.id)).all() == [2]
        assert session.scalars(select(Job.id).order_by(Job.id)).all() == [current.id, job.id]
        assert session.scalars(select(JobEvent.at).order_by(JobEvent.id)).all() == ["2025-10-03T12:15:00Z"]
        assert session.get(Action, old_action.id) is not None
        assert session.scalar(select(SpendEntry.id)) is not None


def test_worker_fails_unknown_job_type_and_stops_after_current_job(tmp_path: Path, monkeypatch: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW - timedelta(minutes=1))
        assert job is not None

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.delitem(HANDLERS, "search")  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        failed = session.get(Job, job.id)
    assert failed is not None
    assert failed.status == "queued"
    assert failed.last_error == "ValueError"

    def stop_after_current(_: Session, __: Job, ___: Deps) -> None:
        main._shutdown_requested = True

    monkeypatch.setitem(HANDLERS, "poll_announcements", stop_after_current)  # type: ignore[attr-defined]
    main.run(config)

    with sessions() as session:
        poll = session.scalar(select(Job).where(Job.type == "poll_announcements"))
    assert poll is not None
    assert poll.status == "done"


def test_worker_gives_legacy_handlers_the_model_from_saved_settings(tmp_path: Path, monkeypatch: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=100,
                top_n=40,
                analysis_threshold=70,
                embedding_model="configured-embed",
                profile_revision=0,
                updated_at="2026-01-01T00:00:00Z",
                provider_base_url="https://provider.test/v1",
                provider_api_key="test-key",
            )
        )
        job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=8))
        assert job is not None
    seen: list[Deps] = []

    def probe(_: Session, __: Job, deps: Deps) -> None:
        seen.append(deps)

    loads: list[str] = []
    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", probe)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        lazy, "SentenceTransformerEmbedder", lambda name, cache_dir: loads.append(name)
    )
    main.run(config, once=True)

    assert len(seen) == 1
    assert isinstance(seen[0].llm, OpenAICompatibleChat)
    assert isinstance(seen[0].embedder, LazyEmbedder)
    assert loads == []  # the embedding model is not loaded by a job that does not embed


def test_worker_lets_handlers_commit_mid_job(tmp_path: Path, monkeypatch: object) -> None:
    """paid_call commits its ledger rows inside a handler; the worker must allow that and still finish the job."""
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=1))
        assert job is not None

    def commits_mid_job(session: Session, _: Job, __: Deps) -> None:
        session.add(SigninAttempt(id=7, attempted_at="2026-01-01T12:00:00Z", success=0))
        session.commit()
        session.add(SigninAttempt(id=8, attempted_at="2026-01-01T12:00:01Z", success=0))

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", commits_mid_job)  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        finished = session.get(Job, job.id)
        assert finished is not None
        assert finished.status == "done"
        assert finished.last_error is None
        assert session.scalars(select(SigninAttempt.id).order_by(SigninAttempt.id)).all() == [7, 8]


def test_worker_sets_action_context_and_closes_action_after_its_last_job(tmp_path: Path, monkeypatch: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        action = open_action(session, "period_search", "button", ("search", 1), now=NOW)
        job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=1))
        assert job is not None
        job.action_id = action.id
    seen: list[int | None] = []

    def probe(_: Session, __: Job, ___: Deps) -> None:
        seen.append(current_action.get())

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", probe)  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        finished = session.get(Action, action.id)
    assert seen == [action.id]
    assert finished is not None
    assert (finished.outcome, finished.finished_at) == ("finished", "2026-01-01T12:15:00Z")


def test_worker_leaves_an_action_open_when_a_sibling_job_fails(tmp_path: Path, monkeypatch: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        action = open_action(session, "period_search", "button", ("search", 1), now=NOW)
        failed_job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=2))
        sibling = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=1))
        assert failed_job is not None and sibling is not None
        failed_job.action_id = sibling.action_id = action.id
        failed_job.max_attempts = 1

    def fails(_: Session, __: Job, ___: Deps) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", fails)  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        action = session.get(Action, action.id)
        queued = session.get(Job, sibling.id)
    assert action is not None
    assert (action.finished_at, action.outcome) == (None, None)
    assert queued is not None
    assert queued.status == "queued"


def test_worker_closes_action_as_failed_when_an_earlier_sibling_failed(tmp_path: Path, monkeypatch: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        action = open_action(session, "period_search", "button", ("search", 1), now=NOW)
        failed_job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=2))
        finished_job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=1))
        assert failed_job is not None and finished_job is not None
        failed_job.action_id = finished_job.action_id = action.id
        failed_job.max_attempts = 1

    def fails(_: Session, __: Job, ___: Deps) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", fails)  # type: ignore[attr-defined]
    main.run(config, once=True)
    monkeypatch.setitem(HANDLERS, "search", lambda _session, _job, _deps: None)  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        closed = session.get(Action, action.id)
    assert closed is not None
    assert (closed.outcome, closed.finished_at) == ("failed", "2026-01-01T12:15:00Z")


def test_worker_start_reclaims_interrupted_job_and_releases_its_reservation(
    tmp_path: Path, monkeypatch: object
) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.add(_settings(run_times='["05:30"]'))
        job = enqueue(session, "search", {}, run_at=NOW - timedelta(minutes=1))
        assert job is not None
        assert claim_next(session, NOW - timedelta(minutes=1)) is job
        entry = reserve(
            session,
            day="2026-01-01",
            stage="judge",
            model="model",
            estimate_micros=25,
            job_id=job.id,
        )
        assert isinstance(entry, SpendEntry)

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setattr(main, "tick", lambda *_: None)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", lambda *_: None)  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        recovered = session.get(Job, job.id)
        released = session.get(SpendEntry, entry.id)
        assert recovered is not None and released is not None
        assert (recovered.status, recovered.attempts) == ("done", 2)
        assert released.status == "released"
        assert committed_micros(session, "2026-01-01") == 0


def test_worker_start_reclaims_job_interrupted_in_the_same_second(tmp_path: Path, monkeypatch: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.add(_settings(run_times='["05:30"]'))
        job = enqueue(session, "search", {}, run_at=NOW)
        assert job is not None
        assert claim_next(session, NOW) is job
        entry = reserve(
            session,
            day="2026-01-01",
            stage="judge",
            model="model",
            estimate_micros=25,
            job_id=job.id,
        )
        assert isinstance(entry, SpendEntry)

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setattr(main, "tick", lambda *_: None)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", lambda *_: None)  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        recovered = session.get(Job, job.id)
        released = session.get(SpendEntry, entry.id)
        assert recovered is not None and released is not None
        assert (recovered.status, recovered.attempts) == ("done", 2)
        assert released.status == "released"
        assert committed_micros(session, "2026-01-01") == 0


def test_worker_rolls_back_uncommitted_work_of_a_failed_job(tmp_path: Path, monkeypatch: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=1))
        assert job is not None

    def fails_after_writing(session: Session, _: Job, __: Deps) -> None:
        session.add(SigninAttempt(id=9, attempted_at="2026-01-01T12:00:00Z", success=0))
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", fails_after_writing)  # type: ignore[attr-defined]
    main.run(config, once=True)

    with sessions() as session:
        failed = session.get(Job, job.id)
        assert failed is not None
        assert failed.last_error == "RuntimeError"
        assert session.scalars(select(SigninAttempt.id)).all() == []


def test_worker_failure_log_includes_the_error_class(tmp_path: Path, monkeypatch: object, capsys: object) -> None:
    config = AppConfig(data_dir=tmp_path)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        job = enqueue(session, "search", {}, run_at=NOW - timedelta(hours=1))
        assert job is not None

    def fails(_: Session, __: Job, ___: Deps) -> None:
        raise ValueError("paper text must not be logged")

    monkeypatch.setattr(main, "_utcnow", lambda: NOW)  # type: ignore[attr-defined]
    monkeypatch.setitem(HANDLERS, "search", fails)  # type: ignore[attr-defined]
    main.run(config, once=True)

    output = capsys.readouterr().out
    assert '"msg":"job failed"' in output
    assert '"error_class":"ValueError"' in output


def test_scheduler_polls_once_per_run_time_slot_before_the_screen_jobs_it_releases(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    run = datetime(2026, 1, 1, 5, 30, tzinfo=UTC)
    with sessions.begin() as session:
        session.add(_settings(run_times='["05:30"]'))
        screen = enqueue(session, "screen", {"announcement_id": 1}, run_at=run)
        assert screen is not None
        tick(session, run + timedelta(seconds=3))
        tick(session, run + timedelta(minutes=1))
        claimed = [claim_next(session, run + timedelta(minutes=1)) for _ in range(3)]

    assert [(job.type, job.idempotency_key) for job in claimed if job is not None] == [
        ("poll_announcements", "runpoll:2026-01-01T05:30"),
        ("screen", None),
        ("poll_announcements", "poll:2026-01-01T05:30"),
    ]


def test_a_host_asleep_across_several_run_times_gets_one_run_poll_and_runs_the_overdue_job_once(
    tmp_path: Path,
) -> None:
    sessions = _sessions(tmp_path)
    due = datetime(2026, 1, 1, 5, 30, tzinfo=UTC)
    woke = datetime(2026, 1, 4, 9, 0, tzinfo=UTC)
    with sessions.begin() as session:
        session.add(_settings(run_times='["05:30"]'))
        enqueue(session, "screen", {"announcement_id": 1}, run_at=due)
        tick(session, woke)

    with sessions() as session:
        keys = session.scalars(select(Job.idempotency_key).where(Job.idempotency_key.like("runpoll:%"))).all()
    assert keys == ["runpoll:2026-01-04T05:30"]

    with sessions.begin() as session:
        claimed = []
        while (job := claim_next(session, woke)) is not None:
            complete(session, job)
            claimed.append(job.type)
    assert claimed.count("screen") == 1


def _settings(*, run_times: str) -> Setting:
    return Setting(
        id=1,
        daily_budget_micros=100,
        top_n=40,
        analysis_threshold=70,
        embedding_model="configured-embed",
        profile_revision=0,
        updated_at="2026-01-01T00:00:00Z",
        run_times=run_times,
        time_zone="UTC",
    )
