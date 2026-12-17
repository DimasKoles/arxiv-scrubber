"""Lifecycle and execution context for researcher-visible actions."""

from __future__ import annotations

import json
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Action, AnnouncementPaper, Job, JobEvent, SpendEntry

current_action: ContextVar[int | None] = ContextVar("current_action", default=None)


def open_action(
    session: Session,
    kind: str,
    trigger: str,
    object: tuple[str, int] | None = None,
    *,
    unit_count: int | None = None,
    now: datetime | None = None,
) -> Action:
    """Create an action and return its persistent record."""
    object_kind, object_id = object if object is not None else (None, None)
    action = Action(
        kind=kind,
        trigger=trigger,
        object_kind=object_kind,
        object_id=object_id,
        started_at=_iso(now or datetime.now(UTC)),
        finished_at=None,
        outcome=None,
        reason_key=None,
        next_step_key=None,
        unit_count=unit_count,
    )
    session.add(action)
    session.flush()
    return action


def close_action(
    session: Session,
    action_id: int,
    outcome: str,
    reason: str | None = None,
    next_step: str | None = None,
    *,
    unit_count: int | None = None,
    now: datetime | None = None,
) -> None:
    """Record how an action ended and how many units it processed."""
    action = session.get(Action, action_id)
    if action is None:
        raise ValueError("action not found")
    action.finished_at = _iso(now or datetime.now(UTC))
    action.outcome = outcome
    action.reason_key = reason
    action.next_step_key = next_step
    if unit_count is not None:
        action.unit_count = unit_count


def set_unit_count(session: Session, action_id: int | None, unit_count: int) -> None:
    """Record how many units an action processed, in the unit its cost estimate multiplies by."""
    action = session.get(Action, action_id) if action_id is not None else None
    if action is not None:
        action.unit_count = unit_count


@contextmanager
def action_context(action_id: int | None) -> Generator[None, None, None]:
    """Make an action available to work started in this execution scope."""
    token = current_action.set(action_id)
    try:
        yield
    finally:
        current_action.reset(token)


def close_when_last_job_ends(session: Session, action_id: int | None, *, now: datetime) -> None:
    """Close an action after its last queued or running job reaches a terminal state."""
    if action_id is None:
        return
    statement = select(Job.id).where(
        Job.action_id == action_id,
        Job.status.in_(("queued", "running")),
    )
    unfinished = session.scalar(statement.limit(1))
    if unfinished is None:
        failed = session.scalar(select(Job.id).where(Job.action_id == action_id, Job.status == "failed").limit(1))
        outcome = "failed" if failed is not None else "finished"
        close_action(session, action_id, outcome, unit_count=_unit_count(session, action_id), now=now)


def _unit_count(session: Session, action_id: int) -> int | None:
    """Units the action processed, in the unit its cost estimate multiplies by (ADR-0044)."""
    action = session.get(Action, action_id)
    if action is None:
        return None
    if action.kind == "analyse_now":
        return 1
    if action.kind not in ("digest_run", "run_now"):
        return action.unit_count
    announcement_ids: set[int] = set()
    for payload in session.scalars(select(Job.payload).where(Job.action_id == action_id, Job.type == "screen")):
        announcement_id = json.loads(payload).get("announcement_id")
        if isinstance(announcement_id, int):
            announcement_ids.add(announcement_id)
    if not announcement_ids:
        return 0
    return (
        session.scalar(
            select(func.count())
            .select_from(AnnouncementPaper)
            .where(AnnouncementPaper.announcement_id.in_(announcement_ids))
        )
        or 0
    )


@dataclass(frozen=True)
class ActionFailure:
    """The last failed call of an action: step, connection, model, provider status and a reason code."""

    step: str
    connection: str | None
    model: str
    provider_status: int | None
    reason: str


@dataclass(frozen=True)
class ActionSummary:
    """What one action did and cost, read from its ledger rows and job events (SCR-02)."""

    id: int
    kind: str
    trigger: str
    object_kind: str | None
    object_id: int | None
    started_at: datetime
    finished_at: datetime | None
    outcome: str | None
    reason: str | None
    next_step: str | None
    calls: int
    retries: int
    repairs: int
    switches: int
    models: tuple[tuple[str | None, str], ...]
    tokens_in: int
    tokens_out: int
    money_micros: int
    reported_micros: int
    estimate_micros: int
    quota_calls: int
    paused_until: datetime | None
    interrupted_at: datetime | None
    resumed_at: datetime | None
    failure: ActionFailure | None

    @property
    def running(self) -> bool:
        return self.outcome is None

    @property
    def duration_seconds(self) -> int | None:
        if self.finished_at is None:
            return None
        return max(0, int((self.finished_at - self.started_at).total_seconds()))


def latest_action_id(session: Session, kind: str, object_kind: str, object_id: int) -> int | None:
    """The newest action of a kind on one object, for start screens that link its summary."""
    return session.scalar(
        select(Action.id)
        .where(Action.kind == kind, Action.object_kind == object_kind, Action.object_id == object_id)
        .order_by(Action.id.desc())
        .limit(1)
    )


def summary(session: Session, action_id: int) -> ActionSummary | None:
    """Aggregate an action's calls, models, tokens, money, quota, pauses and failure; None for an unknown id."""
    action = session.get(Action, action_id)
    if action is None:
        return None
    rows = list(session.scalars(select(SpendEntry).where(SpendEntry.action_id == action_id).order_by(SpendEntry.id)))
    models: dict[tuple[str | None, str], None] = {}
    for row in rows:
        models.setdefault((row.connection_label, row.model))
    settled = [row for row in rows if row.status == "settled"]
    priced = [row for row in settled if row.cost_class == "priced"]
    reported = sum(row.actual_micros or 0 for row in priced if row.cost_source == "reported")
    estimate = sum(row.actual_micros or 0 for row in priced if row.cost_source != "reported")
    events = list(session.scalars(select(JobEvent).where(JobEvent.action_id == action_id).order_by(JobEvent.id)))
    interrupted = next((event for event in events if event.kind == "interrupted"), None)
    resumed = next(
        (
            event
            for event in events
            if interrupted is not None and event.id > interrupted.id and event.kind == "started"
        ),
        None,
    )
    return ActionSummary(
        id=action.id,
        kind=action.kind,
        trigger=action.trigger,
        object_kind=action.object_kind,
        object_id=action.object_id,
        started_at=_parse(action.started_at),
        finished_at=_parse(action.finished_at) if action.finished_at else None,
        outcome=action.outcome,
        reason=action.reason_key,
        next_step=action.next_step_key,
        calls=len(rows),
        retries=sum(row.attempt_kind == "retry" for row in rows),
        repairs=sum(row.attempt_kind == "repair" for row in rows),
        switches=sum(row.attempt_kind == "switch" for row in rows),
        models=tuple(models),
        tokens_in=sum(row.input_tokens or 0 for row in rows),
        tokens_out=sum(row.output_tokens or 0 for row in rows),
        money_micros=reported + estimate,
        reported_micros=reported,
        estimate_micros=estimate,
        quota_calls=sum(row.cost_class != "priced" for row in settled),
        paused_until=_paused_until(session, action, events),
        interrupted_at=_parse(interrupted.at) if interrupted is not None else None,
        resumed_at=_parse(resumed.at) if resumed is not None else None,
        failure=_failure(action, rows) if action.outcome == "failed" else None,
    )


def _paused_until(session: Session, action: Action, events: list[JobEvent]) -> datetime | None:
    """When a running action's paused job is due again; None if the action is not waiting on a pause."""
    if action.outcome is not None or not events or events[-1].kind != "paused":
        return None
    due = session.scalar(select(func.min(Job.next_run_at)).where(Job.action_id == action.id, Job.status == "queued"))
    return _parse(due) if due else None


def _failure(action: Action, rows: list[SpendEntry]) -> ActionFailure | None:
    """The newest failed call names the step, connection, model and provider status; the action's key wins."""
    failed = next(
        (row for row in reversed(rows) if row.outcome in ("invalid_reply", "provider_error", "refused")), None
    )
    if failed is None:
        return None
    return ActionFailure(
        step=failed.stage,
        connection=failed.connection_label,
        model=failed.model,
        provider_status=failed.provider_status,
        reason=action.reason_key or str(failed.outcome),
    )


def _parse(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
