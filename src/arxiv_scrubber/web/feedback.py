"""Feedback marks, missed reports, and quality figures."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    Claim,
    Feedback,
    MissedReport,
    Paper,
    PaperVersion,
    Screening,
    Verdict,
)
from arxiv_scrubber.services.feedback import (
    delete_screening_mark,
    delete_verdict_mark,
    quality_figures,
    report_missed,
    save_screening_mark,
    save_verdict_mark,
)
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])


@dataclass(frozen=True)
class FeedbackItem:
    kind: str
    mark: str
    label: str
    delete_url: str


@dataclass(frozen=True)
class VerdictFeedbackTarget:
    paper_id: int
    verdict_id: int


def _screening_mark(session: Session, screening_id: int) -> str | None:
    return session.scalar(select(Feedback.mark).where(Feedback.screening_id == screening_id))


def _verdict_mark(session: Session, verdict_id: int) -> str | None:
    return session.scalar(select(Feedback.mark).where(Feedback.verdict_id == verdict_id))


def _entry_fragment(request: Request, screening_id: int, mark: str | None) -> Response:
    return render(request, "entry_feedback.html", screening_id=screening_id, mark=mark)


def _verdict_fragment(request: Request, verdict_id: int, mark: str | None) -> Response:
    return render(request, "verdict_feedback.html", verdict_id=verdict_id, mark=mark)


@router.post("/screenings/{screening_id}/feedback")
def mark_screening(
    request: Request,
    screening_id: int,
    session: Annotated[Session, Depends(get_session)],
    mark: Annotated[str, Form()] = "",
) -> Response:
    """Save a relevance mark and return the entry button fragment."""
    if session.get(Screening, screening_id) is None:
        raise HTTPException(status_code=404)
    feedback = save_screening_mark(session, screening_id, mark, now=datetime.now(UTC))
    if feedback is None:
        return render(
            request,
            "entry_feedback.html",
            status_code=422,
            screening_id=screening_id,
            mark=_screening_mark(session, screening_id),
            error=translator(request).gettext("mark not valid"),
        )
    session.commit()
    if request.headers.get("HX-Request"):
        return _entry_fragment(request, screening_id, feedback.mark)
    return _page(request, session)


@router.post("/screenings/{screening_id}/feedback/delete")
def undo_screening(request: Request, screening_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Remove a relevance mark and return the entry button fragment."""
    if delete_screening_mark(session, screening_id) is None:
        raise HTTPException(status_code=404)
    session.commit()
    if request.headers.get("HX-Request"):
        return _entry_fragment(request, screening_id, None)
    return _page(request, session)


@router.post("/verdicts/{verdict_id}/feedback")
def mark_verdict(
    request: Request,
    verdict_id: int,
    session: Annotated[Session, Depends(get_session)],
    mark: Annotated[str, Form()] = "",
) -> Response:
    """Save an agree/disagree mark and return the verdict button fragment."""
    if session.get(Verdict, verdict_id) is None:
        raise HTTPException(status_code=404)
    feedback = save_verdict_mark(session, verdict_id, mark, now=datetime.now(UTC))
    if feedback is None:
        return render(
            request,
            "verdict_feedback.html",
            status_code=422,
            verdict_id=verdict_id,
            mark=_verdict_mark(session, verdict_id),
            error=translator(request).gettext("mark not valid"),
        )
    session.commit()
    if request.headers.get("HX-Request"):
        return _verdict_fragment(request, verdict_id, feedback.mark)
    return _page(request, session)


@router.post("/verdicts/{verdict_id}/feedback/delete")
def undo_verdict(request: Request, verdict_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Remove an agree/disagree mark and return the verdict button fragment."""
    if delete_verdict_mark(session, verdict_id) is None:
        raise HTTPException(status_code=404)
    session.commit()
    if request.headers.get("HX-Request"):
        return _verdict_fragment(request, verdict_id, None)
    return _page(request, session)


@router.get("/feedback")
def feedback_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show all marks, missed reports, and feedback quality figures."""
    return _page(request, session)


@router.post("/feedback/missed")
def save_missed_report(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    arxiv_id: Annotated[str, Form()] = "",
    note: Annotated[str, Form()] = "",
) -> Response:
    """Store a missed-paper report or re-render the form with a validation error."""
    report = report_missed(session, arxiv_id, note, now=datetime.now(UTC))
    if report is None:
        return _page(
            request,
            session,
            status_code=422,
            values={"arxiv_id": arxiv_id, "note": note},
            errors={"arxiv_id": translator(request).gettext("identifier not valid")},
        )
    session.commit()
    return _page(request, session, flash=[("info", translator(request).gettext("Missed paper reported"))])


def _page(
    request: Request,
    session: Session,
    *,
    status_code: int = 200,
    values: dict[str, str] | None = None,
    errors: dict[str, str] | None = None,
    flash: list[tuple[str, str]] | None = None,
) -> Response:
    figures = quality_figures(session, now=datetime.now(UTC))
    return render(
        request,
        "feedback.html",
        status_code=status_code,
        show_nav=True,
        figures=figures,
        latest_digest_date=session.scalar(
            select(func.max(Announcement.announce_date)).where(Announcement.status == "ready")
        ),
        verdict_target=_newest_verdict_target(session),
        marks=_marks(session),
        reports=list(
            session.scalars(select(MissedReport).order_by(MissedReport.created_at.desc(), MissedReport.id.desc()))
        ),
        values=values or {"arxiv_id": "", "note": ""},
        errors=errors or {},
        flash=flash or [],
    )


def _newest_verdict_target(session: Session) -> VerdictFeedbackTarget | None:
    """Return a paper verdict that can receive an agree/disagree mark."""
    row = session.execute(
        select(Paper.id, Verdict.id)
        .join(PaperVersion, PaperVersion.paper_id == Paper.id)
        .join(Verdict, Verdict.paper_version_id == PaperVersion.id)
        .where(Verdict.verdict.in_(("supports", "contradicts", "extends")))
        .order_by(Paper.submitted_at.desc(), Paper.created_at.desc(), Verdict.id.desc())
        .limit(1)
    ).one_or_none()
    return VerdictFeedbackTarget(*row) if row is not None else None


def _marks(session: Session) -> list[FeedbackItem]:
    screening_marks = session.execute(
        select(Feedback, Paper)
        .join(Screening, Screening.id == Feedback.screening_id)
        .join(Paper, Paper.id == Screening.paper_id)
        .order_by(Feedback.created_at.desc(), Feedback.id.desc())
    ).all()
    verdict_marks = session.execute(
        select(Feedback, Claim)
        .join(Verdict, Verdict.id == Feedback.verdict_id)
        .join(Claim, Claim.id == Verdict.claim_id)
        .order_by(Feedback.created_at.desc(), Feedback.id.desc())
    ).all()
    marks = [
        FeedbackItem("entry", feedback.mark, paper.title, f"/screenings/{feedback.screening_id}/feedback/delete")
        for feedback, paper in screening_marks
    ]
    marks.extend(
        FeedbackItem("verdict", feedback.mark, claim.text, f"/verdicts/{feedback.verdict_id}/feedback/delete")
        for feedback, claim in verdict_marks
    )
    return sorted(marks, key=lambda item: item.label)
