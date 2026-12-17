"""Durable periodic job scheduling."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import Job, Setting
from arxiv_scrubber.services.actions import open_action
from arxiv_scrubber.services.schedule import latest_run_time, run_slot_key


def tick(session: Session, now: datetime) -> None:
    """Enqueue the current announcement slot, the latest run-time poll and the day's housekeeping run."""
    current = now.astimezone(UTC)
    slot = current.replace(minute=current.minute - current.minute % 30, second=0, microsecond=0)
    slot_key = slot.strftime("%Y-%m-%dT%H:%M")
    day_key = current.strftime("%Y-%m-%d")
    _enqueue_once(session, "poll_announcements", f"poll:{slot_key}", current)
    _enqueue_once(session, "housekeeping", f"housekeeping:{day_key}", current)
    settings = session.get(Setting, 1)
    if settings is not None:
        run_time = latest_run_time(settings, current)
        # One second ahead of the screen jobs the run time releases, so the run's own poll comes first.
        _enqueue_once(
            session,
            "poll_announcements",
            f"runpoll:{run_slot_key(settings, run_time)}",
            run_time - timedelta(seconds=1),
        )
    _open_digest_actions(session, current)


def _open_digest_actions(session: Session, now: datetime) -> None:
    """Attribute each due scheduled announcement job to its own digest action."""
    jobs = session.scalars(
        select(Job).where(
            Job.type == "screen",
            Job.status == "queued",
            Job.next_run_at <= now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            Job.action_id.is_(None),
        )
    )
    for job in jobs:
        announcement_id = json.loads(job.payload).get("announcement_id")
        if isinstance(announcement_id, int):
            job.action_id = open_action(
                session, "digest_run", "schedule", ("announcement", announcement_id), now=now
            ).id


def _enqueue_once(session: Session, type: str, idempotency_key: str, run_at: datetime) -> None:
    """Record one scheduler job per slot, including after successful completion."""
    existing = session.scalar(select(Job.id).where(Job.idempotency_key == idempotency_key))
    if existing is None:
        enqueue(session, type, {}, idempotency_key=idempotency_key, run_at=run_at)
