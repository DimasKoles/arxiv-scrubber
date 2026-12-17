"""Daily announcement digest pages."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from typing import Annotated
from urllib.parse import urlencode

from babel.dates import format_date
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Claim,
    Feedback,
    Job,
    Paper,
    PaperVersion,
    ProfileMethodCategory,
    Screening,
    Verdict,
)
from arxiv_scrubber.domain.relevance import Relation, below_threshold_reason
from arxiv_scrubber.i18n import researcher_today
from arxiv_scrubber.services.connections import limit_pauses
from arxiv_scrubber.services.feedback import has_top_ten_precision_data
from arxiv_scrubber.services.overview import onboarding_state
from arxiv_scrubber.services.ranking import shown_relevance
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.groups import EARLIER, arrange, group_of
from arxiv_scrubber.web.overview import card_context, onboarding_context
from arxiv_scrubber.web.revision import original_month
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
    below_threshold_reason: str | None = None
    topic_score: int | None = None
    method_score: int | None = None
    mark: str | None = None
    revised_version: int | None = None
    first_submitted: date | None = None
    failure_reason: str | None = None
    verdicts: tuple[DigestVerdict, ...] = ()
    paper_version: int = 1


@dataclass(frozen=True)
class DigestVerdict:
    id: int
    label: str
    claim_number: int
    claim_text: str


@dataclass(frozen=True)
class PausedDigest:
    reason: str
    resumes_at: datetime


@dataclass(frozen=True)
class ProcessingAnnouncement:
    category: str
    judged: int
    total: int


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


def _below_threshold_reason(screening: Screening, category: str, method_categories: set[str]) -> str | None:
    if screening.grp != "none" or screening.relation is None:
        return None
    reason = below_threshold_reason(
        Relation(screening.relation),
        screening.topic_score or 0,
        screening.method_score or 0,
        method_category=category in method_categories,
    )
    return reason.value if reason is not None else None


def _entries(session: Session, announce_date: str, ready_ids: list[int] | None = None) -> list[DigestEntry]:
    """Load all digest rows in one joined query and choose one row for duplicate papers."""
    rows = session.execute(
        select(
            Screening,
            Paper,
            Announcement.category,
            Feedback.mark,
            AnnouncementPaper.kind,
            Verdict.id,
            Verdict.verdict,
            Verdict.claim_id,
            Claim.text,
        )
        .join(Paper, Paper.id == Screening.paper_id)
        .join(Announcement, Announcement.id == Screening.announcement_id)
        .outerjoin(Feedback, Feedback.screening_id == Screening.id)
        .outerjoin(
            AnnouncementPaper,
            (AnnouncementPaper.announcement_id == Screening.announcement_id)
            & (AnnouncementPaper.paper_id == Screening.paper_id),
        )
        .outerjoin(
            PaperVersion,
            (PaperVersion.paper_id == Screening.paper_id) & (PaperVersion.version == Screening.paper_version),
        )
        .outerjoin(Verdict, (Verdict.paper_version_id == PaperVersion.id) & (Verdict.verdict != "unrelated"))
        .outerjoin(Claim, Claim.id == Verdict.claim_id)
        .where(Announcement.announce_date == announce_date)
    ).all()
    if ready_ids is not None:
        rows = [row for row in rows if row[0].announcement_id in ready_ids]
    by_paper: dict[int, tuple[Screening, Paper, str | None, int, str | None, str]] = {}
    verdicts: dict[tuple[int, int], list[DigestVerdict]] = {}
    for screening, paper, category, mark, kind, verdict_id, label, claim_number, claim_text in rows:
        if verdict_id is not None:
            verdicts.setdefault((paper.id, screening.paper_version), []).append(
                DigestVerdict(verdict_id, label, claim_number, claim_text)
            )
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
            by_paper[paper.id] = (screening, paper, mark, relevance, kind, category)
    # model-scored rows first: a similarity-derived shown_score is not comparable with a model score, and it
    # saturates, so ranked-only rows keep their raw similarity order
    ranked = sorted(by_paper.values(), key=lambda row: (row[0].score is None, -_strength(row[0]), -row[0].id))
    method_categories = (
        set(session.scalars(select(ProfileMethodCategory.category)))
        if any(screening.grp == "none" and screening.relation is not None for screening, *_ in ranked)
        else set()
    )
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
            below_threshold_reason=_below_threshold_reason(screening, category, method_categories),
            topic_score=screening.topic_score,
            method_score=screening.method_score,
            mark=mark,
            revised_version=screening.paper_version if kind == "replaced" else None,
            first_submitted=original_month(paper.arxiv_id) if kind == "replaced" else None,
            failure_reason=screening.failure_reason if screening.status == "analysis_failed" else None,
            paper_version=screening.paper_version,
        )
        for screening, paper, mark, relevance, kind, category in ranked
    ]
    entries = arrange(entries)
    versions = {paper.id: screening.paper_version for screening, paper, _, _, _, _ in by_paper.values()}
    return [
        replace(
            entry,
            verdicts=tuple(
                sorted(
                    {
                        verdict.id: verdict for verdict in verdicts.get((entry.paper_id, versions[entry.paper_id]), ())
                    }.values(),
                    key=lambda verdict: (verdict.claim_number, verdict.id),
                )
            ),
        )
        for entry in entries
    ]


_SORTS = {"default", "topic", "method", "newest"}
_VERDICTS = {"any", "supports", "contradicts", "extends", "without_verdict"}


def _filtered_entries(entries: list[DigestEntry], verdict: str) -> list[DigestEntry]:
    if verdict == "any":
        return entries
    if verdict == "without_verdict":
        return [entry for entry in entries if entry.status == "analysed" and not entry.verdicts]
    return [
        entry
        for entry in entries
        if entry.status == "analysed" and any(item.label == verdict for item in entry.verdicts)
    ]


def _sorted_entries(entries: list[DigestEntry], sort: str) -> list[DigestEntry]:
    if sort == "default":
        return entries
    field = {"topic": "topic_score", "method": "method_score", "newest": "paper_version"}[sort]

    def key(entry: DigestEntry) -> tuple[int, int, int, int]:
        value = getattr(entry, field)
        return (_GROUP_RANK[entry.group], value is None, -(value or 0), -entry.screening_id)

    return sorted(entries, key=key)


def _paused_digest(session: Session, announcements: list[Announcement]) -> PausedDigest | None:
    """Return the earliest paused screen job for this digest day, if any."""
    announcement_ids = {announcement.id for announcement in announcements}
    paused: list[Job] = []
    for job in session.scalars(
        select(Job).where(Job.type == "screen", Job.status == "queued", Job.paused_reason.is_not(None))
    ):
        try:
            payload = json.loads(job.payload)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("announcement_id") in announcement_ids:
            paused.append(job)
    if not paused:
        return None
    job = min(paused, key=lambda item: item.next_run_at)
    return PausedDigest(
        reason=job.paused_reason or "signed_out",
        resumes_at=datetime.strptime(job.next_run_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC),
    )


def _state(announcements: list[Announcement], paused: PausedDigest | None) -> str:
    states = {announcement.status for announcement in announcements}
    if not announcements or states == {"no_announcement"}:
        return "no_announcement"
    if "unavailable" in states:
        return "unavailable"
    if paused is not None:
        return "paused"
    if states & {"pending", "processing"}:
        return "processing"
    return "ready"


def _processing_announcements(session: Session, announcements: list[Announcement]) -> list[ProcessingAnnouncement]:
    """Return per-category judging progress for announcements that are still being processed."""
    return [
        ProcessingAnnouncement(
            category=announcement.category,
            judged=session.scalar(
                select(func.count())
                .select_from(Screening)
                .where(Screening.announcement_id == announcement.id, Screening.score.is_not(None))
            )
            or 0,
            total=session.scalar(
                select(func.count())
                .select_from(AnnouncementPaper)
                .where(AnnouncementPaper.announcement_id == announcement.id)
            )
            or 0,
        )
        for announcement in announcements
        if announcement.status in {"pending", "processing"}
    ]


def _context(
    session: Session,
    announce_date: str,
    language: str,
    *,
    sort: str = "default",
    verdict: str = "any",
    show_below: bool = False,
) -> dict[str, object]:
    announcements = list(
        session.scalars(
            select(Announcement).where(Announcement.announce_date == announce_date).order_by(Announcement.id)
        )
    )
    dates = list(session.scalars(select(Announcement.announce_date).distinct().order_by(Announcement.announce_date)))
    initial_state = _state(announcements, None)
    paused = _paused_digest(session, announcements) if initial_state == "processing" else None
    state = _state(announcements, paused)
    ready_ids = [announcement.id for announcement in announcements if announcement.status == "ready"]
    entries = []
    if ready_ids:
        entries = _sorted_entries(_filtered_entries(_entries(session, announce_date, ready_ids), verdict), sort)
    precision_has_data = has_top_ten_precision_data(session, now=datetime.now(UTC))
    index = dates.index(announce_date) if announce_date in dates else -1

    def display_date(value: str, pattern: str) -> str:
        return format_date(date.fromisoformat(value), pattern, locale=language)

    return {
        "announce_date": announce_date,
        "announce_date_label": display_date(announce_date, "EEEE, d MMMM y"),
        "previous_date": dates[index - 1] if index > 0 else None,
        "previous_date_label": display_date(dates[index - 1], "d MMMM") if index > 0 else None,
        "next_date": dates[index + 1] if 0 <= index < len(dates) - 1 else None,
        "next_date_label": display_date(dates[index + 1], "d MMMM") if 0 <= index < len(dates) - 1 else None,
        "today_date": researcher_today("UTC").isoformat(),
        "state": state,
        "processing_announcements": _processing_announcements(session, announcements),
        "has_ready_categories": bool(ready_ids),
        "paused": paused,
        "limit_pauses": limit_pauses(session) if paused is not None else [],
        "entries": entries,
        "show_precision_hint": state == "ready" and bool(entries) and not precision_has_data,
        "below_threshold_entries": [entry for entry in entries if entry.group == "none"],
        "show_below": show_below,
        "sort": sort,
        "verdict": verdict,
        "query_string": urlencode({"sort": sort, "verdict": verdict}),
        "budget_reached": state == "ready"
        and any(
            entry.status in {"ranked only — budget reached", "screened only — budget reached"} for entry in entries
        ),
        "restored_from_search": state == "ready"
        and any(announcement.source == "backfill" for announcement in announcements),
    }


@router.get("/digest")
def latest_digest(session: Annotated[Session, Depends(get_session)]) -> Response:
    """Send the menu's Digest item to the newest announcement digest, or home before the first one."""
    latest = session.scalar(select(Announcement.announce_date).order_by(Announcement.announce_date.desc()).limit(1))
    return RedirectResponse(f"/digest/{latest}" if latest else "/", status_code=303)


@router.get("/digest/{announce_date}")
def digest_page(request: Request, announce_date: str, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Render one announce-day digest, or its polling status fragment for HTMX."""
    try:
        date.fromisoformat(announce_date)
    except ValueError as error:
        raise HTTPException(status_code=404) from error
    sort = request.query_params.get("sort", "default")
    verdict = request.query_params.get("verdict", "any")
    context = _context(
        session,
        announce_date,
        getattr(request.state, "lang", "en"),
        sort=sort if sort in _SORTS else "default",
        verdict=verdict if verdict in _VERDICTS else "any",
        show_below=request.query_params.get("show_below") == "1",
    )
    if request.headers.get("HX-Request"):
        return render(request, "digest_status.html", **context)  # type: ignore[arg-type]
    return render(request, "digest.html", show_nav=True, **context)  # type: ignore[arg-type]


@router.get("/digest/{announce_date}/below-threshold")
def below_threshold_fragment(
    request: Request, announce_date: str, session: Annotated[Session, Depends(get_session)]
) -> Response:
    """Render the deferred below-threshold cards when their group is opened."""
    try:
        date.fromisoformat(announce_date)
    except ValueError as error:
        raise HTTPException(status_code=404) from error
    sort = request.query_params.get("sort", "default")
    verdict = request.query_params.get("verdict", "any")
    context = _context(
        session,
        announce_date,
        getattr(request.state, "lang", "en"),
        sort=sort if sort in _SORTS else "default",
        verdict=verdict if verdict in _VERDICTS else "any",
    )
    return render(request, "digest_below_threshold.html", **context)  # type: ignore[arg-type]


@router.get("/")
def home(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show the overview card once onboarding is finished, otherwise the onboarding steps that remain."""
    state = onboarding_state(session)
    if state.finished:
        return render(request, "overview.html", show_nav=True, **card_context(request, session))
    return render(request, "home.html", show_nav=True, **onboarding_context(state))
