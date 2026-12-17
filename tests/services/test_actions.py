"""Tests for action lifecycle and attribution context."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.actions import (
    action_context,
    close_action,
    close_when_last_job_ends,
    current_action,
    open_action,
)

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    return session_factory(make_engine(tmp_path / DATABASE_FILENAME))


def test_open_and_close_action_records_its_lifecycle(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        action = open_action(session, "analyse_now", "button", ("paper", 8), now=NOW)
        close_action(session, action.id, "finished", now=NOW)

    assert (action.kind, action.trigger, action.object_kind, action.object_id) == ("analyse_now", "button", "paper", 8)
    assert (action.started_at, action.finished_at, action.outcome, action.reason_key, action.next_step_key) == (
        "2026-01-01T12:00:00Z",
        "2026-01-01T12:00:00Z",
        "finished",
        None,
        None,
    )


@pytest.mark.parametrize(
    ("kind", "unit_count"),
    [
        ("import", 3),
        ("draft_extraction", 1),
        ("paper_question", 1),
        ("period_search", 4),
        ("initial_review", 4),
    ],
)
def test_close_action_preserves_existing_unit_count(tmp_path: Path, kind: str, unit_count: int) -> None:
    with _sessions(tmp_path).begin() as session:
        action = open_action(session, kind, "button", unit_count=unit_count, now=NOW)
        close_action(session, action.id, "finished", now=NOW)

        assert action.unit_count == unit_count


@pytest.mark.parametrize(
    ("kind", "unit_count"),
    [
        ("import", 3),
        ("draft_extraction", 1),
        ("paper_question", 1),
        ("period_search", 4),
        ("initial_review", 4),
    ],
)
def test_job_completion_preserves_existing_unit_count(tmp_path: Path, kind: str, unit_count: int) -> None:
    with _sessions(tmp_path).begin() as session:
        action = open_action(session, kind, "button", unit_count=unit_count, now=NOW)
        with action_context(action.id):
            job = enqueue(session, "search", {}, run_at=NOW)
        assert job is not None
        job.status = "done"

        close_when_last_job_ends(session, action.id, now=NOW)

        assert action.unit_count == unit_count


def test_action_context_is_scoped_and_enqueue_inherits_it(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        action = open_action(session, "period_search", "button", ("search", 3), now=NOW)
        assert current_action.get() is None
        with action_context(action.id):
            job = enqueue(session, "search", {}, run_at=NOW)
            assert current_action.get() == action.id
        assert current_action.get() is None

    assert job is not None
    assert job.action_id == action.id
