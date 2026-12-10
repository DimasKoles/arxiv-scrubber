"""Tests for the run schedule: deferring paid digest work to the researcher's run times (AC-13, AC-14)."""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv import FullText, ListingItem
from arxiv_scrubber.adapters.embed import FakeEmbedder
from arxiv_scrubber.adapters.llm.client import Usage
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import claim_next, complete, enqueue, pause
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Announcement, Job, Screening, Setting
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.arxiv_calendar import expected_publication_at
from arxiv_scrubber.services.ingest import ingest_announcement, listing_item_payload
from arxiv_scrubber.services.schedule import late_runs, latest_run_time, next_run_time, ran_late, run_now
from arxiv_scrubber.worker.registry import HANDLERS, Deps
from arxiv_scrubber.worker.scheduler import tick

RUN = datetime(2026, 1, 5, 5, 30, tzinfo=UTC)
ITEM = ListingItem(
    arxiv_id="2601.00001",
    version=1,
    kind="new",
    title="A paper",
    abstract="An abstract.",
    authors=["Ada Lovelace"],
    categories=["cs.AI"],
)


def _sessions(tmp_path: Path, run_times: list[str] | None = None, time_zone: str = "UTC") -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        if settings is None:
            settings = Setting(
                id=1,
                daily_budget_micros=100,
                top_n=40,
                analysis_threshold=70,
                embedding_model="configured-embed",
                profile_revision=0,
                updated_at="2026-01-01T00:00:00Z",
            )
            session.add(settings)
        settings.run_times = json.dumps(run_times or ["05:30"])
        settings.time_zone = time_zone
    return sessions


def _announcement(session: Session, announce_date: str = "2026-01-05") -> int:
    announcement = Announcement(
        announce_date=announce_date,
        category="cs.AI",
        status="processing",
        attempts=0,
        last_error=None,
        published_at=None,
        ready_at=None,
        created_at="2026-01-05T02:00:00Z",
    )
    session.add(announcement)
    session.flush()
    return announcement.id


def _screen_job(session: Session) -> Job:
    job = session.scalar(select(Job).where(Job.type == "screen"))
    assert job is not None
    return job


def test_expected_publication_is_midnight_us_eastern_at_the_start_of_the_announce_date() -> None:
    assert expected_publication_at(date(2026, 1, 5)) == datetime(2026, 1, 5, 5, 0, tzinfo=UTC)
    assert expected_publication_at(date(2026, 7, 6)) == datetime(2026, 7, 6, 4, 0, tzinfo=UTC)


def test_next_and_latest_run_time_follow_the_local_clock_in_the_saved_zone(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, ["05:30", "17:00"], "America/New_York")
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        now = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)  # 07:00 local
        assert next_run_time(settings, now) == datetime(2026, 1, 5, 22, 0, tzinfo=UTC)
        assert latest_run_time(settings, now) == datetime(2026, 1, 5, 10, 30, tzinfo=UTC)
        assert next_run_time(settings, datetime(2026, 1, 5, 22, 0, tzinfo=UTC)) == datetime(
            2026, 1, 5, 22, 0, tzinfo=UTC
        )


def test_run_times_stay_at_the_same_local_time_across_a_daylight_saving_change(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, ["05:30"], "America/New_York")
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        before = next_run_time(settings, datetime(2026, 3, 7, 11, 0, tzinfo=UTC))
        after = next_run_time(settings, before + timedelta(seconds=1))
        following = next_run_time(settings, after + timedelta(seconds=1))
    assert before == datetime(2026, 3, 8, 9, 30, tzinfo=UTC)  # 05:30 EDT, the day the clocks change
    assert after == datetime(2026, 3, 9, 9, 30, tzinfo=UTC)
    assert following == datetime(2026, 3, 10, 9, 30, tzinfo=UTC)
    previous = latest_run_time(settings, before - timedelta(seconds=1))
    assert previous == datetime(2026, 3, 7, 10, 30, tzinfo=UTC)  # 05:30 EST the day before: a 23-hour day


def test_an_announcement_between_run_times_waits_for_the_next_run_time(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    noticed = datetime(2026, 1, 5, 2, 0, tzinfo=UTC)
    with sessions.begin() as session:
        ingest_announcement(session, _announcement(session), [ITEM], noticed)

    with sessions.begin() as session:
        assert _screen_job(session).scheduled_for == "2026-01-05T05:30:00Z"
        assert claim_next(session, RUN - timedelta(seconds=1)) is None
        claimed = claim_next(session, RUN)
        assert claimed is not None and claimed.type == "screen"


def test_an_announcement_collected_after_a_missed_run_time_runs_at_once(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    woke = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
    with sessions.begin() as session:
        ingest_announcement(session, _announcement(session), [ITEM], woke)

    with sessions.begin() as session:
        job = _screen_job(session)
        assert job.scheduled_for == "2026-01-05T05:30:00Z"
        assert claim_next(session, woke) is job
        assert ran_late(job.scheduled_for or "", woke)


def test_run_now_moves_waiting_screen_jobs_up_and_leaves_other_jobs(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    now = datetime(2026, 1, 5, 3, 0, tzinfo=UTC)
    with sessions.begin() as session:
        ingest_announcement(session, _announcement(session), [ITEM], now - timedelta(hours=1))
        other = enqueue(session, "search", {}, run_at=RUN)
        assert other is not None

    with sessions.begin() as session:
        assert run_now(session, now) == 1
        assert _screen_job(session).next_run_at == "2026-01-05T03:00:00Z"
        assert session.get(Job, other.id).next_run_at == "2026-01-05T05:30:00Z"  # type: ignore[union-attr]
        assert claim_next(session, now) is not None
        assert run_now(session, now) == 0


def test_ran_late_means_more_than_five_minutes_after_the_scheduled_time() -> None:
    started = datetime(2026, 1, 5, 5, 35, tzinfo=UTC)
    assert not ran_late("2026-01-05T05:30:00Z", started)
    assert ran_late("2026-01-05T05:30:00Z", started + timedelta(seconds=1))


def test_backfilled_announcements_are_not_reported_as_late_runs(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        announcement_id = _announcement(session)
        announcement = session.get(Announcement, announcement_id)
        assert announcement is not None
        announcement.source = "backfill"
        job = enqueue(session, "screen", {"announcement_id": announcement_id}, run_at=RUN)
        assert job is not None
        job.status = "done"
        job.scheduled_for = "2026-01-05T05:30:00Z"
        job.locked_at = "2026-01-05T09:00:00Z"

    with sessions() as session:
        assert late_runs(session) == []


def test_a_run_time_poll_feeds_that_run(tmp_path: Path) -> None:
    """A poll at the run time ingests a just-published announcement and its screen job is due in the same run."""
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        tick(session, RUN + timedelta(seconds=1))
        session.add(
            Announcement(
                announce_date="2026-01-05",
                category="cs.AI",
                status="processing",
                attempts=0,
                last_error=None,
                published_at=None,
                ready_at=None,
                created_at="2026-01-05T05:20:00Z",
            )
        )
        poll = claim_next(session, RUN + timedelta(seconds=1))
        assert poll is not None
        assert (poll.type, poll.idempotency_key) == ("poll_announcements", "runpoll:2026-01-05T05:30")
        ingest_announcement(session, 1, [ITEM], RUN + timedelta(seconds=2))

    with sessions.begin() as session:
        screen = [
            job for job in iter(lambda: claim_next(session, RUN + timedelta(seconds=2)), None) if job.type == "screen"
        ]
    assert [job.scheduled_for for job in screen] == ["2026-01-05T05:30:00Z"]


class _CountingModel:
    """Judge every paper as unrelated and count the paid calls."""

    def __init__(self) -> None:
        self.calls = 0

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        del model, prompt_chars, max_tokens
        return 10

    def complete_json(self, *, model: str, system: str, user: str, schema: Any, max_tokens: int, **_: object) -> Any:
        del model, system, max_tokens
        self.calls += 1
        ids = [int(found) for found in re.findall(r"^id=(\d+)$", user, flags=re.MULTILINE)]
        papers = [
            {
                "id": i,
                "topic": 5,
                "method": 5,
                "relation": "unrelated",
                "reason": "Unrelated.",
                "needs_full_text": False,
            }
            for i in ids
        ]
        return schema.model_validate({"papers": papers}), Usage(1, 1, 10)


class _NoArxiv:
    def fetch_full_text(self, arxiv_id: str, version: int) -> FullText:
        raise AssertionError("no full text expected")


def test_papers_are_ranked_for_free_when_noticed_and_judged_only_at_the_run_time(tmp_path: Path) -> None:
    """AC-13: the ingest job ranks at once without a model call; the deferred screen job pays at the run time."""
    sessions = _sessions(tmp_path)
    noticed = datetime(2026, 1, 5, 2, 0, tzinfo=UTC)
    model = _CountingModel()
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.model_screen = "screen-model"
        announcement_id = _announcement(session)
        payload = {"announcement_id": announcement_id, "items": [listing_item_payload(ITEM)]}
        assert enqueue(session, "ingest_announcement", payload, run_at=noticed) is not None

    def deps(now: datetime) -> Deps:
        return Deps(arxiv=_NoArxiv(), llm=model, embedder=FakeEmbedder(), clock=lambda: now)

    with sessions.begin() as session:
        ingest = claim_next(session, noticed)
        assert ingest is not None and ingest.type == "ingest_announcement"
        HANDLERS["ingest_announcement"](session, ingest, deps(noticed))
        complete(session, ingest)

    with sessions.begin() as session:
        ranked = list(session.scalars(select(Screening)))
        announcement = session.get(Announcement, announcement_id)
        assert announcement is not None
        assert [(row.status, row.rank_similarity is not None, row.score) for row in ranked] == [("ranked", True, None)]
        assert announcement.status != "ready"
        assert model.calls == 0
        assert claim_next(session, RUN - timedelta(seconds=1)) is None

    with sessions() as session:  # a plain session: the paid call commits its ledger rows inside the handler
        screen = claim_next(session, RUN)
        assert screen is not None and screen.type == "screen"
        HANDLERS["screen"](session, screen, deps(RUN))
        complete(session, screen)
        session.commit()

    with sessions() as session:
        announcement = session.get(Announcement, announcement_id)
        assert announcement is not None
        assert announcement.status == "ready"
        assert model.calls == 1


def test_a_missed_run_keeps_its_start_so_the_ran_late_status_survives_completion(tmp_path: Path) -> None:
    """AC-14: after the catch-up job finishes, the application can still tell that it started late."""
    sessions = _sessions(tmp_path)
    woke = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
    with sessions.begin() as session:
        ingest_announcement(session, _announcement(session), [ITEM], woke)
    with sessions.begin() as session:
        job = _screen_job(session)
        assert claim_next(session, woke) is job
        complete(session, job)

    with sessions() as session:
        assert [job.scheduled_for for job in late_runs(session)] == ["2026-01-05T05:30:00Z"]


def test_a_paused_run_resumed_at_its_next_run_time_does_not_show_as_late(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    due = datetime(2026, 1, 5, 5, 30, tzinfo=UTC)
    next_run = datetime(2026, 1, 5, 17, 0, tzinfo=UTC)
    with sessions.begin() as session:
        ingest_announcement(session, _announcement(session), [ITEM], due)
    with sessions.begin() as session:
        job = _screen_job(session)
        assert claim_next(session, due) is job
        pause(session, job, next_run, "limit_reached")
    with sessions.begin() as session:
        job = _screen_job(session)
        assert claim_next(session, next_run) is job
        complete(session, job)

    with sessions() as session:
        assert late_runs(session) == []
