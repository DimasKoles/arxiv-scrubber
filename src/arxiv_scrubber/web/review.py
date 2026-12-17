"""Initial-review estimate, confirmation, status, and results pages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any

from babel.support import Translations
from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Feedback, Job, Paper, Review, Screening, Setting, SpendEntry
from arxiv_scrubber.domain.errors import ReviewInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.relevance import Group, order_key
from arxiv_scrubber.domain.review import ReviewStatus
from arxiv_scrubber.services.connections import limit_pauses
from arxiv_scrubber.services.review import (
    STOPPED,
    WAITING_FOR_ARXIV,
    category_count,
    confirm,
    estimate_calls,
    free_limit_usd,
    free_limit_warnings,
    highlights,
    rerun,
    start_estimate,
)
from arxiv_scrubber.web.actions import review_action_context
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import render_message, role_title
from arxiv_scrubber.web.model_notice import ModelNotice, model_notice
from arxiv_scrubber.web.revision import original_month, replaced_paper_ids
from arxiv_scrubber.web.status import retry_time, safe_job_error
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])


@dataclass(frozen=True)
class ReviewEntry:
    """The fields the review templates need for one screened paper."""

    paper_id: int
    arxiv_id: str
    title: str
    screening_id: int
    topic_score: int | None
    method_score: int | None
    reason: str | None
    full_text_read: bool
    status: str | None
    mark: str | None
    revised_version: int | None = None
    first_submitted: date | None = None


@dataclass(frozen=True)
class ReviewProgress:
    """The current review stage, its completed work units and the overall percent of the whole review."""

    stage: str
    percent: int = 0
    done: int | None = None
    total: int | None = None
    analysed: int | None = None


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _usd(value: str) -> Decimal | None:
    if not value.strip():
        return None
    try:
        return Decimal(value)
    except InvalidOperation:
        raise ReviewInvalid(Message("review.limit_positive")) from None


def _date_values() -> dict[str, str]:
    end = datetime.now(UTC).date()
    return {"period_start": (end - timedelta(days=30)).isoformat(), "period_end": end.isoformat()}


def _start_page(
    request: Request,
    session: Session,
    values: dict[str, str],
    errors: dict[str, str],
    notice: ModelNotice | None,
    *,
    status_code: int = 200,
) -> Response:
    return render(
        request,
        "review/start.html",
        status_code=status_code,
        show_nav=True,
        values=values,
        errors=errors,
        model_notice=notice,
        previous_reviews=_previous_reviews(session),
    )


def _model_notice(request: Request, session: Session) -> ModelNotice | None:
    return model_notice(request, session, "review", "screen", "extract", "analyse")


@router.get("/review/start")
def review_start_form(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show the period form, prefilled with the last thirty days, behind a notice when a model is not connected."""
    return _start_page(request, session, _date_values(), {}, _model_notice(request, session))


def _previous_reviews(session: Session) -> list[dict[str, object]]:
    """Summarise prior review runs without exposing model output or provider errors."""
    reviews = session.scalars(select(Review).order_by(Review.created_at.desc(), Review.id.desc()).limit(10)).all()
    return [
        {
            "id": review.id,
            "period_start": review.period_start,
            "period_end": review.period_end,
            "status": review.status,
            "papers": session.scalar(
                select(func.count()).select_from(Screening).where(Screening.review_id == review.id)
            )
            or 0,
            "spent_usd": (
                session.scalar(
                    select(func.coalesce(func.sum(SpendEntry.actual_micros), 0)).where(
                        SpendEntry.review_id == review.id, SpendEntry.status == "settled"
                    )
                )
                or 0
            )
            / 1_000_000,
        }
        for review in reviews
    ]


@router.post("/review/start")
def start_review(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    period_start: Annotated[str, Form()] = "",
    period_end: Annotated[str, Form()] = "",
) -> Response:
    """Create an estimate only after the period is syntactically valid."""
    values = {"period_start": period_start, "period_end": period_end}
    start, end = _parse_date(period_start), _parse_date(period_end)
    if start is None or end is None:
        gettext = translator(request).gettext
        errors = {
            name: gettext("Enter a date in YYYY-MM-DD format.")
            for name, value in values.items()
            if _parse_date(value) is None
        }
        return _start_page(request, session, values, errors, _model_notice(request, session), status_code=422)
    try:
        review = start_estimate(session, start, end, now=datetime.now(UTC))
        session.commit()
    except ReviewInvalid as error:
        session.rollback()
        notice = _model_notice(request, session)
        # The notice already says which model is missing and links to the Connections page.
        if notice and error.message.code == "model.role_unavailable":
            failures: dict[str, str] = {}
        else:
            failures = {"period_end": render_message(error.message, translator(request))}
        return _start_page(request, session, values, failures, notice, status_code=422)
    return RedirectResponse(f"/review/{review.id}", status_code=303)


def _entries(session: Session, review_id: int, group: Group) -> list[ReviewEntry]:
    rows = session.execute(
        select(Screening, Paper, Feedback.mark)
        .join(Paper, Paper.id == Screening.paper_id)
        .outerjoin(Feedback, Feedback.screening_id == Screening.id)
        .where(Screening.review_id == review_id, Screening.grp == group.value)
    ).all()
    replaced = replaced_paper_ids(session, {paper.id for _, paper, _ in rows})
    entries = [
        ReviewEntry(
            paper_id=paper.id,
            arxiv_id=paper.arxiv_id,
            title=paper.title,
            screening_id=screening.id,
            topic_score=screening.topic_score,
            method_score=screening.method_score,
            reason=screening.reason,
            full_text_read=bool(screening.full_text_read),
            status=_limit_label(screening.status),
            mark=mark,
            revised_version=screening.paper_version if paper.id in replaced else None,
            first_submitted=original_month(paper.arxiv_id) if paper.id in replaced else None,
        )
        for screening, paper, mark in rows
    ]
    return sorted(
        entries,
        key=lambda entry: (order_key(entry.topic_score or 0, entry.method_score or 0), entry.screening_id),
    )


def _limit_label(status: str) -> str | None:
    return {
        "not_judged_limit": "not judged — review limit reached",
        "not_analysed_limit": "not analysed — review limit reached",
    }.get(status)


def _review_context(session: Session, review: Review, translations: Translations) -> dict[str, Any]:
    hidden = _entries(session, review.id, Group.NONE)
    direct = _entries(session, review.id, Group.DIRECT)
    other = _entries(session, review.id, Group.OTHER)
    return {
        "review": review,
        "direct": direct,
        "other": other,
        "hidden": hidden,
        "highlights": highlights(session, review.id),
        "highlight_marks": dict(
            session.execute(select(Feedback.verdict_id, Feedback.mark).where(Feedback.verdict_id.is_not(None))).all()
        ),
        "entry_count": len(direct) + len(other) + len(hidden),
        "running": review.status in {ReviewStatus.ESTIMATING.value, ReviewStatus.RUNNING.value},
        "progress": _review_progress(session, review),
        "failure_message": _failure_message(review, translations),
        **review_action_context(session, review.id, translations),
        **_retry_context(session, review.id, translations),
    }


def _failure_message(review: Review, translations: Translations) -> str:
    # Rows written before the message keys existed hold the English text itself.
    if review.last_error in {"review.stopped", STOPPED}:
        return translations.gettext("The review stopped because of an error.")
    if review.last_error == WAITING_FOR_ARXIV:
        return translations.gettext("Waiting for arXiv.")
    return review.last_error or translations.gettext("The review failed.")


# Share of the overall bar given to each stage: listing, judging, deep analysis.
_LISTING_SHARE, _JUDGING_SHARE = 10, 60


def _review_progress(session: Session, review: Review) -> ReviewProgress:
    """Derive cheap, pollable progress from the review's existing screening rows.

    One overall percent covers the whole review and never goes down: listing fills the first 10 %, judging the next
    60 % and deep analysis the last 30 %. The stage counts are kept separately for the stage line.
    """
    rows = session.execute(select(Screening.status, Screening.grp).where(Screening.review_id == review.id)).all()
    total = len(rows)
    analysis_rows = [(status, group) for status, group in rows if group in {"direct", "other"}]
    pending_analysis = sum(status in {"scored", "analysis_queued"} for status, _ in analysis_rows)
    analysed = len(analysis_rows) - pending_analysis
    if review.status == ReviewStatus.DONE.value:
        return ReviewProgress("complete", 100, total, total, analysed)
    remaining = _listing_categories_remaining(session, review.id)
    if remaining:
        categories = max(category_count(session), remaining)
        return ReviewProgress("listing", _LISTING_SHARE * (categories - remaining) // categories)
    ranked = sum(status == "ranked" for status, _ in rows)
    if ranked:
        judged = total - ranked
        return ReviewProgress("judging", _LISTING_SHARE + _JUDGING_SHARE * judged // total, judged, total)
    base = _LISTING_SHARE + _JUDGING_SHARE
    if not analysis_rows:
        return ReviewProgress("analysing", base)
    return ReviewProgress(
        "analysing", base + (100 - base) * analysed // len(analysis_rows), analysed, len(analysis_rows)
    )


def _listing_categories_remaining(session: Session, review_id: int) -> int:
    """How many categories a queued or active worker still has to list for the review."""
    jobs = session.scalars(
        select(Job).where(Job.type == "review_run", Job.status.in_(("queued", "running"))).order_by(Job.id.desc())
    )
    for job in jobs:
        try:
            payload = json.loads(job.payload)
        except (TypeError, ValueError):
            continue
        if payload.get("review_id") == review_id:
            return len(payload.get("categories") or [])
    return 0


def _retrying_job(session: Session, review_id: int) -> Job | None:
    """Return the active retry for this review without relying on database-specific JSON queries."""
    jobs = session.scalars(
        select(Job).where(Job.status == "queued", Job.attempts > 0, Job.last_error.is_not(None)).order_by(Job.id.desc())
    )
    for job in jobs:
        try:
            if json.loads(job.payload).get("review_id") == review_id:
                return job
        except (TypeError, ValueError):
            continue
    return None


def _waits_in_queue(session: Session, review_id: int) -> bool:
    """Whether this review's job has not started because an earlier job is running or due before it."""
    for job in session.scalars(select(Job).where(Job.status == "queued", Job.attempts == 0).order_by(Job.id)):
        try:
            if json.loads(job.payload).get("review_id") != review_id:
                continue
        except (TypeError, ValueError):
            continue
        earlier = session.scalar(
            select(Job.id)
            .where(
                Job.id != job.id,
                or_(
                    Job.status == "running",
                    and_(
                        Job.status == "queued",
                        Job.paused_reason.is_(None),
                        or_(
                            Job.next_run_at < job.next_run_at, and_(Job.next_run_at == job.next_run_at, Job.id < job.id)
                        ),
                    ),
                ),
            )
            .limit(1)
        )
        return earlier is not None
    return False


def _retry_context(session: Session, review_id: int, translations: Translations) -> dict[str, Any]:
    """Build the safe retry fields shared by estimate and running review status fragments."""
    job = _retrying_job(session, review_id)
    settings = session.get(Setting, 1)
    return {
        "retrying_job": job,
        "retry_time": retry_time(job, settings) if job is not None and settings is not None else None,
        "retry_reason": safe_job_error(job.last_error, translations) if job is not None else None,
        "limit_pauses": limit_pauses(session),
        "queued": _waits_in_queue(session, review_id),
    }


def _estimate_page(
    request: Request,
    session: Session,
    review: Review,
    *,
    errors: dict[str, str] | None = None,
    limit: str = "",
    status_code: int = 200,
) -> Response:
    return render(
        request,
        "review/estimate.html",
        status_code=status_code,
        show_nav=True,
        review=review,
        calls=_localized_call_estimates(session, review, translator(request)),
        free_warnings=free_limit_warnings(session, review, day=datetime.now(UTC).date().isoformat()),
        free_limit=free_limit_usd(session, review),
        errors=errors or {},
        limit=limit,
        running=review.status == ReviewStatus.ESTIMATING.value,
        **_retry_context(session, review.id, translator(request)),
    )


def _localized_call_estimates(
    session: Session, review: Review, translations: Translations
) -> list[dict[str, str | int]]:
    """Replace internal work identifiers with the human-facing role and stage names."""
    names = {
        "judging": role_title("judging", translations),
        "analysis": translations.gettext("Deep analysis"),
        "reading papers for analysis": translations.gettext("Reading papers for analysis"),
    }
    return [
        {"work": names.get(call.work, call.work), "connection": call.connection, "calls": call.calls}
        for call in estimate_calls(session, review)
    ]


@router.get("/review/{review_id}")
def review_page(request: Request, review_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show an estimate awaiting confirmation or the papers placed so far."""
    review = session.get(Review, review_id)
    if review is None:
        raise HTTPException(status_code=404)
    if review.status in {ReviewStatus.ESTIMATING.value, ReviewStatus.AWAITING_CONFIRMATION.value}:
        return _estimate_page(request, session, review)
    context = _review_context(session, review, translator(request))
    if request.headers.get("HX-Request"):
        return render(request, "review/status.html", **context)
    return render(request, "review/result.html", show_nav=True, **context)


@router.get("/review/{review_id}/status")
def review_status(request: Request, review_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Refresh only the estimate or review status region for HTMX."""
    review = session.get(Review, review_id)
    if review is None:
        raise HTTPException(status_code=404)
    if review.status in {ReviewStatus.ESTIMATING.value, ReviewStatus.AWAITING_CONFIRMATION.value}:
        return render(
            request,
            "review/estimate_status.html",
            review=review,
            calls=_localized_call_estimates(session, review, translator(request)),
            free_warnings=free_limit_warnings(session, review, day=datetime.now(UTC).date().isoformat()),
            free_limit=free_limit_usd(session, review),
            running=review.status == "estimating",
            failure_message=_failure_message(review, translator(request)),
            **_retry_context(session, review.id, translator(request)),
        )
    response = render(request, "review/status.html", **_review_context(session, review, translator(request)))
    if review.status != ReviewStatus.RUNNING.value:
        response.headers["HX-Refresh"] = "true"
    return response


@router.post("/review/{review_id}/confirm")
def confirm_review(
    request: Request,
    review_id: int,
    session: Annotated[Session, Depends(get_session)],
    limit: Annotated[str, Form()] = "",
) -> Response:
    """Confirm the displayed estimate; a free-only review may leave the limit empty for its safety cap."""
    review = session.get(Review, review_id)
    if review is None:
        raise HTTPException(status_code=404)
    try:
        confirm(session, review_id, _usd(limit), now=datetime.now(UTC))
        session.commit()
    except ReviewInvalid as error:
        session.rollback()
        return _estimate_page(
            request,
            session,
            review,
            errors={"limit": render_message(error.message, translator(request))},
            limit=limit,
            status_code=422,
        )
    return RedirectResponse(f"/review/{review_id}", status_code=303)


@router.post("/review/{review_id}/rerun")
def rerun_review(request: Request, review_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Reuse the period of a finished review and request a fresh estimate."""
    try:
        review = rerun(session, review_id, now=datetime.now(UTC))
        session.commit()
    except (ReviewInvalid, ValueError) as error:
        session.rollback()
        detail = (
            render_message(error.message, translator(request))
            if isinstance(error, ReviewInvalid)
            else "Something went wrong."
        )
        raise HTTPException(status_code=422, detail=detail) from error
    return RedirectResponse(f"/review/{review.id}", status_code=303)
