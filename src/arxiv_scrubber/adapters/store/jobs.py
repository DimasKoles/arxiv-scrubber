"""Storage operations for durable background jobs."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import Select, and_, or_, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Job, JobEvent, SpendEntry
from arxiv_scrubber.services.actions import current_action

_STALE_LOCK_AFTER = timedelta(minutes=30)
_MAX_BACKOFF = timedelta(hours=6)
logger = logging.getLogger(__name__)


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
        action_id=current_action.get(),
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

    if job.status == "running":
        _release_reservations(session, job, now)
        _record_event(session, job, "interrupted", now)
        logger.info("stale job reclaimed", extra={"job": job.id})
    paused_reason = job.paused_reason
    was_interrupted = (
        session.scalar(select(JobEvent.kind).where(JobEvent.job_id == job.id).order_by(JobEvent.id.desc()).limit(1))
        == "interrupted"
    )
    job.status = "running"
    job.locked_at = now_iso
    job.paused_reason = None
    job.attempts += 1
    event_kind = "resumed" if paused_reason is not None or was_interrupted else "started"
    _record_event(session, job, event_kind, now, paused_reason)
    session.flush()
    return job


def reclaim_interrupted(session: Session, started_at: datetime) -> list[int]:
    """Requeue jobs left running by the prior single-worker process.

    Startup recovery runs before this process can claim work, so a lock written
    at or before the second in which it starts belongs to the prior process.
    Release only its still-reserved ledger entries, retaining them as an audit
    trail.
    """
    started_at_iso = _iso(started_at)
    jobs = session.scalars(
        select(Job).where(Job.status == "running", Job.locked_at <= started_at_iso).order_by(Job.id)
    ).all()
    reclaimed: list[int] = []
    for job in jobs:
        _release_reservations(session, job, started_at)
        _record_event(session, job, "interrupted", started_at)
        job.status = "queued"
        job.locked_at = None
        job.next_run_at = started_at_iso
        job.paused_reason = None
        reclaimed.append(job.id)
        logger.info("interrupted job reclaimed", extra={"job": job.id})
    session.flush()
    return reclaimed


def complete(session: Session, job: Job, *, now: datetime | None = None) -> None:
    """Mark a successfully handled job as finished, keeping ``locked_at`` as the time it last started."""
    job.status = "done"
    job.last_error = None
    now = now or datetime.now(UTC)
    job.finished_at = _iso(now)
    _record_event(session, job, "finished", now)
    session.add(job)


def fail(session: Session, job: Job, error: str, now: datetime) -> None:
    """Retry a failed job with exponential backoff or dead-letter it."""
    job.last_error = error
    job.locked_at = None
    if job.attempts >= job.max_attempts:
        job.status = "failed"
        job.finished_at = _iso(now)
        _record_event(session, job, "failed", now, "job_error")
    else:
        job.status = "queued"
        job.next_run_at = _iso(now + min(timedelta(seconds=2**job.attempts * 60), _MAX_BACKOFF))
        _record_event(session, job, "retried", now, "job_error")
    session.add(job)


def pause(session: Session, job: Job, until: datetime, reason: str, *, now: datetime | None = None) -> None:
    """Requeue a running digest job for its next schedule without spending an attempt."""
    if reason not in {"limit_reached", "signed_out", "model_unavailable"}:
        raise ValueError("reason must be limit_reached, signed_out or model_unavailable")
    job.status = "queued"
    job.locked_at = None
    job.next_run_at = _iso(until)
    if job.scheduled_for is not None:
        job.scheduled_for = job.next_run_at  # the run moves with the pause, so it does not show as late
    job.paused_reason = reason
    _record_event(session, job, "paused", now or datetime.now(UTC), reason)
    job.attempts = max(0, job.attempts - 1)
    session.add(job)


def _release_reservations(session: Session, job: Job, now: datetime) -> None:
    """Release active ledger entries from an interrupted job."""
    now_iso = _iso(now)
    entries = session.scalars(
        select(SpendEntry).where(SpendEntry.job_id == job.id, SpendEntry.status == "reserved").order_by(SpendEntry.id)
    ).all()
    for entry in entries:
        entry.status = "released"
        entry.outcome = "interrupted"
        entry.settled_at = now_iso
        logger.info("orphaned reservation released", extra={"job": job.id, "entry": entry.id})


def _record_event(session: Session, job: Job, kind: str, now: datetime, reason_key: str | None = None) -> None:
    """Record a safe journal event for a researcher-visible job."""
    if job.action_id is None:
        return
    session.add(
        JobEvent(
            action_id=job.action_id,
            job_id=job.id,
            job_type=job.type,
            kind=kind,
            reason_key=reason_key,
            attempt=job.attempts,
            at=_iso(now),
        )
    )


def _iso(value: datetime) -> str:
    """Convert a timestamp into the application's canonical UTC text format."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
