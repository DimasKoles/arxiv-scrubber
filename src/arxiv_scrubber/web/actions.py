"""Action summary page and its polling fragment (SCR-02)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Researcher
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.services.actions import ActionSummary, latest_action_id, summary
from arxiv_scrubber.services.journal import format_amount
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.templating import render, translator

router = APIRouter()

_REASONS = frozenset(
    {
        "limit_reached",
        "budget_reached",
        "signed_out",
        "model_unavailable",
        "invalid_reply",
        "provider_error",
        "refused",
        "interrupted",
        "job_error",
    }
)
_NEXT_STEPS = frozenset({"resume_tomorrow", "none"})


@router.get("/actions/{action_id}")
def action_page(
    request: Request,
    action_id: int,
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[Researcher, Depends(require_researcher)],
) -> Response:
    """Show one action's summary, or its progress while it runs."""
    context = summary_context(request, session, action_id)
    if context is None:
        raise HTTPException(status_code=404)
    return render(request, "actions/page.html", show_nav=True, **context)


@router.get("/actions/{action_id}/status")
def action_status(
    request: Request,
    action_id: int,
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[Researcher, Depends(require_researcher)],
) -> Response:
    """Polling fragment: progress while the action runs, the summary once it ended."""
    context = summary_context(request, session, action_id)
    if context is None:
        raise HTTPException(status_code=404)
    return render(request, "actions/status.html", **context)


def summary_context(request: Request, session: Session, action_id: int) -> dict[str, Any] | None:
    """Template values for the summary of one action; None for an unknown id."""
    found = summary(session, action_id)
    if found is None:
        return None
    translations = translator(request)
    zone = _zone(getattr(request.state, "time_zone", "UTC"))
    return {
        "action": found,
        "running": found.running,
        "reason_text": _reason_text(found.reason, translations) if found.reason or found.outcome == "stopped" else None,
        "failure_reason_text": _reason_text(found.failure.reason, translations) if found.failure else None,
        "next_step_text": _next_step_text(found, translations),
        "journal_link": _journal_link(found, zone),
        "money": format_amount(found.money_micros),
        "reported_money": format_amount(found.reported_micros),
        "estimate_money": format_amount(found.estimate_micros) if found.estimate_micros else None,
    }


def _reason_text(key: str | None, translations: Any) -> str:
    code = f"action.reason.{key}" if key in _REASONS else "action.reason.unknown"
    return render_message(Message(code), translations)


def _next_step_text(action: ActionSummary, translations: Any) -> str | None:
    """What happens next; only a stopped, failed or paused action has a next step to name."""
    if action.next_step in _NEXT_STEPS:
        return render_message(Message(f"action.next.{action.next_step}"), translations)
    if action.outcome == "stopped":
        return render_message(Message("action.next.none"), translations)
    return None


def _journal_link(action: ActionSummary, zone: ZoneInfo) -> str:
    """The journal view of exactly this action, never the action-kind filter."""
    start = action.started_at.astimezone(zone).date()
    end = (action.finished_at or datetime.now(UTC)).astimezone(zone).date()
    return f"/journal?action_id={action.id}&from={start.isoformat()}&to={max(start, end).isoformat()}"


def _zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def review_action_context(session: Session, review_id: int, translations: Any) -> dict[str, Any]:
    """The newest initial-review action of a review: its summary link and, if it failed, the cause."""
    action_id = latest_action_id(session, "initial_review", "review", review_id)
    found = summary(session, action_id) if action_id is not None else None
    failure = found.failure if found is not None else None
    return {
        "action_id": action_id,
        "action_failure": failure,
        "action_failure_reason": _reason_text(failure.reason, translations) if failure is not None else None,
    }
