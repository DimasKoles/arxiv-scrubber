"""Tests for the unit count recorded when an action ends (ADR-0044)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Action, Announcement, AnnouncementPaper, Paper
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.actions import close_when_last_job_ends, open_action

NOW = datetime(2026, 1, 1, 12, 15, tzinfo=UTC)
STAMP = "2026-01-01T00:00:00Z"


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    return session_factory(make_engine(tmp_path / DATABASE_FILENAME))


def _announcement(session: Session, paper_count: int) -> int:
    announcement = Announcement(
        announce_date="2026-01-01", category="cs.AI", status="processing", attempts=0, created_at=STAMP
    )
    session.add(announcement)
    session.flush()
    for number in range(paper_count):
        paper = Paper(
            arxiv_id=f"2601.{announcement.id}{number:04d}",
            latest_version=1,
            title="A paper",
            abstract="",
            authors="[]",
            categories="[]",
            submitted_at=None,
            created_at=STAMP,
            updated_at=STAMP,
        )
        session.add(paper)
        session.flush()
        session.add(AnnouncementPaper(announcement_id=announcement.id, paper_id=paper.id, kind="new"))
    return announcement.id


def _finish(session: Session, kind: str, job_type: str, payload: dict[str, int]) -> Action:
    action = open_action(session, kind, "button", now=NOW)
    job = enqueue(session, job_type, payload, run_at=NOW)
    assert job is not None
    job.action_id = action.id
    job.status = "done"
    close_when_last_job_ends(session, action.id, now=NOW)
    return action


def test_digest_and_run_now_count_the_screened_papers_of_their_announcements(tmp_path: Path) -> None:
    with _sessions(tmp_path).begin() as session:
        announcement_id = _announcement(session, 3)
        digest = _finish(session, "digest_run", "screen", {"announcement_id": announcement_id})
        run_now = _finish(session, "run_now", "screen", {"announcement_id": announcement_id})

        assert (digest.outcome, digest.unit_count) == ("finished", 3)
        assert (run_now.outcome, run_now.unit_count) == ("finished", 3)


def test_analyse_now_counts_one_paper(tmp_path: Path) -> None:
    with _sessions(tmp_path).begin() as session:
        action = _finish(session, "analyse_now", "analyse_paper", {"paper_version_id": 1})

        assert action.unit_count == 1


def test_actions_without_an_estimate_unit_stay_null(tmp_path: Path) -> None:
    with _sessions(tmp_path).begin() as session:
        action = _finish(session, "connection_test", "search", {})

        assert action.unit_count is None
