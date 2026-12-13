"""Storage operations for durable background jobs."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from sqlalchemy import Select, and_, or_, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Job

_STALE_LOCK_AFTER = timedelta(minutes=30)
_MAX_BACKOFF = timedelta(hours=6)


def enqueue(
    session: Session,
    type: str,
    payload: dict[object, object],
    *,
    idempotency_key: str | None = None,
    run_at: datetime | None = None,
) -> Job | None:
    """Queue a job unless an unfinished job already has the supplied key."""
    if idempotency_key is not None:
        existing = session.scalar(
            select(Job.id).where(
                Job.idempotency_key == idempotency_key,
                Job.status.in_(("queued", "running")),
            )
        )
        if existing is not None:
            return None

    now = run_at or datetime.now(UTC)
    job = Job(
        type=type,
        payload=json.dumps(payload, separators=(",", ":")),
        idempotency_key=idempotency_key,
        status="queued",
        attempts=0,
        max_attempts=5,
        next_run_at=_iso(now),
        locked_at=None,
        last_error=None,
        paused_reason=None,
        scheduled_for=None,
        created_at=_iso(now),
        finished_at=None,
    )
    session.add(job)
    session.flush()
    return job


def claim_next(session: Session, now: datetime) -> Job | None:
    """Claim the oldest due job or a job whose lock has gone stale."""
    now_iso = _iso(now)
    stale_before = _iso(now - _STALE_LOCK_AFTER)
    candidates: Select[Job] = (
        select(Job)
        .where(
            or_(
                and_(Job.status == "queued", Job.next_run_at <= now_iso),
                and_(Job.status == "running", Job.locked_at < stale_before),
            )
        )
        .order_by(Job.next_run_at, Job.id)
    )
    job = session.scalar(candidates)
    if job is None:
        return None

    job.status = "running"
    job.locked_at = now_iso
    job.paused_reason = None
    job.attempts += 1
    session.flush()
    return job


def complete(session: Session, job: Job) -> None:
    """Mark a successfully handled job as finished, keeping ``locked_at`` as the time it last started."""
    job.status = "done"
    job.last_error = None
    job.finished_at = _iso(datetime.now(UTC))
    session.add(job)


def fail(session: Session, job: Job, error: str, now: datetime) -> None:
    """Retry a failed job with exponential backoff or dead-letter it."""
    job.last_error = error
    job.locked_at = None
    if job.attempts >= job.max_attempts:
        job.status = "failed"
        job.finished_at = _iso(now)
    else:
        job.status = "queued"
        job.next_run_at = _iso(now + min(timedelta(seconds=2**job.attempts * 60), _MAX_BACKOFF))
    session.add(job)


def pause(session: Session, job: Job, until: datetime, reason: str) -> None:
    """Requeue a running digest job for its next schedule without spending an attempt."""
    if reason not in {"limit_reached", "signed_out", "model_unavailable"}:
        raise ValueError("reason must be limit_reached, signed_out or model_unavailable")
    job.status = "queued"
    job.locked_at = None
    job.next_run_at = _iso(until)
    if job.scheduled_for is not None:
        job.scheduled_for = job.next_run_at  # the run moves with the pause, so it does not show as late
    job.paused_reason = reason
    job.attempts = max(0, job.attempts - 1)
    session.add(job)


def _iso(value: datetime) -> str:
    """Convert a timestamp into the application's canonical UTC text format."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
