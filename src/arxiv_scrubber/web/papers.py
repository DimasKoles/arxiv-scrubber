"""Paper details and manual deep-analysis requests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import Claim, Feedback, Job, Paper, PaperVersion, Screening, Verdict
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.settings import load_settings
from arxiv_scrubber.web.templating import render

router = APIRouter(dependencies=[Depends(require_researcher)])


@dataclass(frozen=True)
class PaperDetail:
    id: int
    arxiv_id: str
    version: int
    title: str
    authors: str
    categories: str
    score: int | None
    reason: str | None
    screening_status: str | None
    failure_reason: str | None = None


@dataclass(frozen=True)
class PaperVerdict:
    id: int
    claim_text: str
    label: str
    quote: str | None
    paper_version: int
    stale_reason: str | None
    mark: str | None = None


def _display_list(value: str) -> str:
    try:
        items = json.loads(value)
    except json.JSONDecodeError:
        return ""
    return ", ".join(item for item in items if isinstance(item, str)) if isinstance(items, list) else ""


def _screening(session: Session, paper_id: int) -> Screening | None:
    return session.scalar(
        select(Screening)
        .where(Screening.paper_id == paper_id)
        .order_by(Screening.updated_at.desc(), Screening.id.desc())
    )


def _latest_version(session: Session, paper: Paper) -> PaperVersion:
    version = session.scalar(
        select(PaperVersion).where(PaperVersion.paper_id == paper.id, PaperVersion.version == paper.latest_version)
    )
    if version is None:
        raise HTTPException(status_code=404)
    return version


def _stale_label(value: str | None) -> str | None:
    if value is None:
        return None
    return {"new_version": "new paper version", "claim_changed": "claim changed"}.get(value, value)


def _verdicts(session: Session, paper_id: int) -> list[PaperVerdict]:
    rows = session.execute(
        select(Verdict, Claim, PaperVersion, Feedback.mark)
        .join(Claim, Claim.id == Verdict.claim_id)
        .join(PaperVersion, PaperVersion.id == Verdict.paper_version_id)
        .outerjoin(Feedback, Feedback.verdict_id == Verdict.id)
        .where(PaperVersion.paper_id == paper_id, Verdict.verdict != "unrelated")
        .order_by(PaperVersion.version, Verdict.id)
    ).all()
    consequential = {"supports", "contradicts", "extends"}
    return [
        PaperVerdict(
            id=verdict.id,
            claim_text=claim.text,
            label="unclear" if verdict.verdict in consequential and not verdict.quote else verdict.verdict,
            quote=verdict.quote if verdict.quote else None,
            paper_version=version.version,
            stale_reason=_stale_label(verdict.stale_reason),
            mark=mark,
        )
        for verdict, claim, version, mark in rows
    ]


def _active_job(session: Session, version_id: int, profile_revision: int) -> Job | None:
    return session.scalar(
        select(Job)
        .where(
            Job.idempotency_key == f"analyse:{version_id}:{profile_revision}",
            Job.status.in_(("queued", "running")),
        )
        .order_by(Job.id)
    )


def _context(session: Session, paper_id: int) -> dict[str, object]:
    paper = session.get(Paper, paper_id)
    if paper is None:
        raise HTTPException(status_code=404)
    version = _latest_version(session, paper)
    screening = _screening(session, paper.id)
    settings = load_settings(session)
    status = screening.status if screening is not None else None
    return {
        "paper": PaperDetail(
            id=paper.id,
            arxiv_id=paper.arxiv_id,
            version=paper.latest_version,
            title=paper.title,
            authors=_display_list(paper.authors),
            categories=_display_list(paper.categories),
            score=screening.score if screening is not None else None,
            reason=screening.reason if screening is not None else None,
            screening_status=status,
            failure_reason=screening.failure_reason if screening is not None else None,
        ),
        "verdicts": _verdicts(session, paper.id),
        "analysis_running": _active_job(session, version.id, settings.profile_revision) is not None,
    }


@router.get("/papers/{paper_id}")
def paper_page(request: Request, paper_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Render paper metadata and every consequential verdict."""
    context = _context(session, paper_id)
    if request.headers.get("HX-Request"):
        return render(request, "analysis_status.html", **context)  # type: ignore[arg-type]
    return render(request, "paper.html", show_nav=True, **context)  # type: ignore[arg-type]


@router.post("/papers/{paper_id}/reanalyse")
def reanalyse(request: Request, paper_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Queue exactly one current-version deep-analysis job for the active profile revision."""
    paper = session.get(Paper, paper_id)
    if paper is None:
        raise HTTPException(status_code=404)
    version = _latest_version(session, paper)
    settings = load_settings(session)
    screening = _screening(session, paper.id)
    job = enqueue(
        session,
        "analyse_paper",
        {"paper_version_id": version.id, "screening_id": screening.id if screening is not None else None},
        idempotency_key=f"analyse:{version.id}:{settings.profile_revision}",
        run_at=datetime.now(UTC),
    )
    if job is not None and screening is not None:
        screening.status = "analysis_queued"
        screening.updated_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    session.commit()
    return render(request, "analysis_status.html", paper_id=paper.id, queued=job is not None, running=True)
