"""The run schedule: when paid digest work may run (ADR-0021)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, time, timedelta
from typing import Protocol, cast
from zoneinfo import ZoneInfo

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Announcement, Job, Setting

RAN_LATE_AFTER = timedelta(minutes=5)


class ScheduleSettings(Protocol):
    """The settings columns that define the schedule."""

    run_times: str
    time_zone: str


def next_run_time(settings: ScheduleSettings, now: datetime) -> datetime:
    """Return the first run time at or after ``now`` as a UTC instant."""
    return min(instant for instant in _run_instants(settings, now) if instant >= now)


def next_digest_run(session: Session, now: datetime) -> datetime:
    """Return when a paused digest job resumes: the next scheduled run, or a day on without settings."""
    settings = session.get(Setting, 1)
    if settings is None:
        return now + timedelta(hours=24)
    return next_run_time(settings, now + timedelta(seconds=1))


def latest_run_time(settings: ScheduleSettings, now: datetime) -> datetime:
    """Return the most recent run time at or before ``now`` as a UTC instant."""
    return max(instant for instant in _run_instants(settings, now) if instant <= now)


def run_slot_key(settings: ScheduleSettings, instant: datetime) -> str:
    """Name a run time by its local date and clock time, so a slot is the same one all day."""
    return instant.astimezone(ZoneInfo(settings.time_zone)).strftime("%Y-%m-%dT%H:%M")


def run_now(session: Session, now: datetime | None = None, *, action_id: int | None = None) -> int:
    """Let every waiting ``screen`` job start at once and return how many were moved up."""
    stamp = _iso(now or datetime.now(UTC))
    result = session.execute(
        update(Job)
        .where(Job.type == "screen", Job.status == "queued", Job.next_run_at > stamp)
        .values(next_run_at=stamp, action_id=action_id)
    )
    return cast(int, result.rowcount)  # type: ignore[attr-defined]


def ran_late(scheduled_for: str, started_at: datetime) -> bool:
    """Return whether a job started more than five minutes after the run time it was given."""
    due = datetime.fromisoformat(scheduled_for).astimezone(UTC)
    return started_at.astimezone(UTC) - due > RAN_LATE_AFTER


def late_runs(session: Session, limit: int = 5) -> list[Job]:
    """List the latest finished ``screen`` jobs that started more than five minutes after their run time."""
    finished = session.scalars(
        select(Job)
        .where(Job.type == "screen", Job.status == "done", Job.scheduled_for.is_not(None), Job.locked_at.is_not(None))
        .order_by(Job.finished_at.desc(), Job.id.desc())
        .limit(50)
    )
    late = []
    for job in finished:
        payload = json.loads(job.payload)
        announcement_id = payload.get("announcement_id") if isinstance(payload, dict) else None
        announcement = session.get(Announcement, announcement_id) if isinstance(announcement_id, int) else None
        if announcement is not None and announcement.source == "backfill":
            continue
        if ran_late(cast(str, job.scheduled_for), datetime.fromisoformat(cast(str, job.locked_at))):
            late.append(job)
    return late[:limit]


def _run_instants(settings: ScheduleSettings, around: datetime) -> list[datetime]:
    """List the run times on the local days around ``around``, in the saved time zone."""
    zone = ZoneInfo(settings.time_zone)
    today = around.astimezone(zone).date()
    clock_times = [time.fromisoformat(value) for value in cast(list[str], json.loads(settings.run_times))]
    return sorted(
        datetime.combine(today + timedelta(days=offset), clock, tzinfo=zone).astimezone(UTC)
        for offset in range(-1, 3)
        for clock in clock_times
    )


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
