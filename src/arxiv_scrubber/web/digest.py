"""Daily announcement digest pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Announcement, Feedback, Paper, Screening
from arxiv_scrubber.services.ranking import shown_relevance
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.groups import EARLIER, arrange, group_of
from arxiv_scrubber.web.templating import render

router = APIRouter(dependencies=[Depends(require_researcher)])

_GROUP_RANK = {"direct": 0, "other": 1, EARLIER: 2, "none": 3}


@dataclass(frozen=True)
class DigestEntry:
    paper_id: int
    arxiv_id: str
    title: str
    reason: str | None
    score: int | None
    shown_score: int
    status: str | None
    screening_id: int
    group: str
    topic_score: int | None = None
    method_score: int | None = None
    mark: str | None = None


def _status_label(status: str) -> str | None:
    return {
        "ranked_only_budget": "ranked only — budget reached",
        "screened_only_budget": "screened only — budget reached",
        "analysis_queued": "analysis queued",
        "analysed": "analysed",
        "analysis_failed": "analysis failed",
    }.get(status)


def _digest_group(screening: Screening) -> str:
    """Rows scored before two-axis judging (a score, no group) form their own Earlier scoring section."""
    if screening.grp is None and screening.score is not None:
        return EARLIER
    return group_of(screening.grp)


def _strength(screening: Screening) -> float:
    """Order value within rows of the same kind: the model score, or for ranked-only rows the raw similarity."""
    return screening.score if screening.score is not None else screening.rank_similarity


def _entries(session: Session, announce_date: str) -> list[DigestEntry]:
    """Load all digest rows in one joined query and choose one row for duplicate papers."""
    rows = session.execute(
        select(Screening, Paper, Feedback.mark)
        .join(Paper, Paper.id == Screening.paper_id)
        .join(Announcement, Announcement.id == Screening.announcement_id)
        .outerjoin(Feedback, Feedback.screening_id == Screening.id)
        .where(Announcement.announce_date == announce_date)
    ).all()
    by_paper: dict[int, tuple[Screening, Paper, str | None, int]] = {}
    for screening, paper, mark in rows:
        relevance = screening.score if screening.score is not None else shown_relevance(screening.rank_similarity)
        previous = by_paper.get(paper.id)
        # a row placed in a visible group beats one in Not relevant, a model-scored row beats a ranked-only one
        # (their numbers are on different scales), then the strength and id tie-break
        if previous is None or (
            -_GROUP_RANK[_digest_group(screening)],
            screening.score is not None,
            _strength(screening),
            screening.id,
        ) > (
            -_GROUP_RANK[_digest_group(previous[0])],
            previous[0].score is not None,
            _strength(previous[0]),
            previous[0].id,
        ):
            by_paper[paper.id] = (screening, paper, mark, relevance)
    # model-scored rows first: a similarity-derived shown_score is not comparable with a model score, and it
    # saturates, so ranked-only rows keep their raw similarity order
    ranked = sorted(by_paper.values(), key=lambda row: (row[0].score is None, -_strength(row[0]), -row[0].id))
    entries = [
        DigestEntry(
            paper_id=paper.id,
            arxiv_id=paper.arxiv_id,
            title=paper.title,
            reason=screening.reason,
            score=screening.score,
            shown_score=relevance,
            status=_status_label(screening.status),
            screening_id=screening.id,
            group=_digest_group(screening),
            topic_score=screening.topic_score,
            method_score=screening.method_score,
            mark=mark,
        )
        for screening, paper, mark, relevance in ranked
    ]
    return arrange(entries)


def _state(announcements: list[Announcement]) -> str:
    states = {announcement.status for announcement in announcements}
    if not announcements or states == {"no_announcement"}:
        return "no_announcement"
    if "unavailable" in states:
        return "unavailable"
    if states & {"pending", "processing"}:
        return "processing"
    return "ready"


def _context(session: Session, announce_date: str) -> dict[str, object]:
    announcements = list(
        session.scalars(
            select(Announcement).where(Announcement.announce_date == announce_date).order_by(Announcement.id)
        )
    )
    dates = list(session.scalars(select(Announcement.announce_date).distinct().order_by(Announcement.announce_date)))
    state = _state(announcements)
    entries = _entries(session, announce_date) if state == "ready" else []
    index = dates.index(announce_date) if announce_date in dates else -1
    return {
        "announce_date": announce_date,
        "previous_date": dates[index - 1] if index > 0 else None,
        "next_date": dates[index + 1] if 0 <= index < len(dates) - 1 else None,
        "state": state,
        "entries": entries,
        "budget_reached": state == "ready"
        and any(
            entry.status in {"ranked only — budget reached", "screened only — budget reached"} for entry in entries
        ),
        "restored_from_search": state == "ready"
        and any(announcement.source == "backfill" for announcement in announcements),
    }


@router.get("/digest/{announce_date}")
def digest_page(request: Request, announce_date: str, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Render one announce-day digest, or its polling status fragment for HTMX."""
    context = _context(session, announce_date)
    if request.headers.get("HX-Request"):
        return render(request, "digest_status.html", **context)  # type: ignore[arg-type]
    return render(request, "digest.html", show_nav=True, **context)  # type: ignore[arg-type]


@router.get("/")
def home(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Redirect to the newest announcement digest, retaining an empty state before the first one."""
    latest = session.scalar(select(Announcement.announce_date).order_by(Announcement.announce_date.desc()).limit(1))
    if latest is not None:
        return RedirectResponse(f"/digest/{latest}", status_code=303)
    return render(request, "home.html", show_nav=True)
