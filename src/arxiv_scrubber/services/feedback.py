"""Persist researcher feedback and calculate its quality figures."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    Feedback,
    MissedReport,
    Paper,
    PaperVersion,
    Screening,
    Verdict,
)
from arxiv_scrubber.domain.arxiv_ids import parse_arxiv_id
from arxiv_scrubber.domain.errors import InvalidArxivId
from arxiv_scrubber.services.ranking import shown_relevance

_RELEVANCE_MARKS = frozenset({"relevant", "not_relevant"})
_VERDICT_MARKS = frozenset({"agree", "disagree"})
_CONSEQUENTIAL_VERDICTS = frozenset({"supports", "contradicts", "extends"})


@dataclass(frozen=True)
class QualityFigures:
    """Counts used to show feedback quality measures."""

    relevant: int
    relevance_total: int
    agree: int
    agreement_total: int
    missed_this_month: int


def save_screening_mark(session: Session, screening_id: int, mark: str, *, now: datetime) -> Feedback | None:
    """Save or replace one relevance mark for a digest entry."""
    if mark not in _RELEVANCE_MARKS:
        return None
    screening = session.get(Screening, screening_id)
    if screening is None:
        return None
    feedback = session.scalar(select(Feedback).where(Feedback.screening_id == screening_id))
    if feedback is None:
        feedback = Feedback(
            screening_id=screening.id,
            verdict_id=None,
            paper_id=screening.paper_id,
            mark=mark,
            created_at=_timestamp(now),
        )
        session.add(feedback)
    else:
        feedback.mark = mark
        feedback.created_at = _timestamp(now)
    return feedback


def delete_screening_mark(session: Session, screening_id: int) -> Screening | None:
    """Undo a relevance mark without changing the digest entry."""
    screening = session.get(Screening, screening_id)
    if screening is None:
        return None
    feedback = session.scalar(select(Feedback).where(Feedback.screening_id == screening_id))
    if feedback is not None:
        session.delete(feedback)
    return screening


def save_verdict_mark(session: Session, verdict_id: int, mark: str, *, now: datetime) -> Feedback | None:
    """Save or replace one agree/disagree mark for a verdict."""
    if mark not in _VERDICT_MARKS:
        return None
    row = session.execute(
        select(Verdict, PaperVersion)
        .join(PaperVersion, PaperVersion.id == Verdict.paper_version_id)
        .where(Verdict.id == verdict_id)
    ).one_or_none()
    if row is None:
        return None
    verdict, version = row
    feedback = session.scalar(select(Feedback).where(Feedback.verdict_id == verdict_id))
    if feedback is None:
        feedback = Feedback(
            screening_id=None,
            verdict_id=verdict.id,
            paper_id=version.paper_id,
            mark=mark,
            created_at=_timestamp(now),
        )
        session.add(feedback)
    else:
        feedback.mark = mark
        feedback.created_at = _timestamp(now)
    return feedback


def delete_verdict_mark(session: Session, verdict_id: int) -> Verdict | None:
    """Undo an agree/disagree mark without changing the verdict."""
    verdict = session.get(Verdict, verdict_id)
    if verdict is None:
        return None
    feedback = session.scalar(select(Feedback).where(Feedback.verdict_id == verdict_id))
    if feedback is not None:
        session.delete(feedback)
    return verdict


def report_missed(session: Session, arxiv_id: str, note: str, *, now: datetime) -> MissedReport | None:
    """Validate and store a missed-paper report, returning None for invalid input."""
    try:
        identifier = parse_arxiv_id(arxiv_id.strip())
    except InvalidArxivId:
        return None
    report = MissedReport(
        arxiv_id=identifier.id,
        note=note.strip() or None,
        created_at=_timestamp(now),
    )
    session.add(report)
    return report


def quality_figures(session: Session, *, now: datetime) -> QualityFigures:
    """Return 28-day top-ten precision, all-time verdict agreement, and monthly missed count."""
    top_screenings = _top_ten_screening_ids(session, now.date())
    relevance_marks = []
    if top_screenings:
        relevance_marks = list(session.scalars(select(Feedback.mark).where(Feedback.screening_id.in_(top_screenings))))
    agreement_marks = list(
        session.scalars(
            select(Feedback.mark)
            .join(Verdict, Verdict.id == Feedback.verdict_id)
            .where(Verdict.verdict.in_(_CONSEQUENTIAL_VERDICTS))
        )
    )
    month_start = now.date().replace(day=1).isoformat()
    missed = session.scalars(select(MissedReport.id).where(MissedReport.created_at >= month_start)).all()
    return QualityFigures(
        relevant=relevance_marks.count("relevant"),
        relevance_total=len(relevance_marks),
        agree=agreement_marks.count("agree"),
        agreement_total=len(agreement_marks),
        missed_this_month=len(missed),
    )


def has_top_ten_precision_data(session: Session, *, now: datetime) -> bool:
    """Return whether the top-ten precision metric has at least one qualifying mark."""
    top_screenings = _top_ten_screening_ids(session, now.date())
    return bool(
        top_screenings
        and session.scalar(select(Feedback.id).where(Feedback.screening_id.in_(top_screenings)).limit(1)) is not None
    )


def _top_ten_screening_ids(session: Session, today: date) -> set[int]:
    cutoff = (today - timedelta(days=28)).isoformat()
    rows = session.execute(
        select(Screening, Paper, Announcement)
        .join(Paper, Paper.id == Screening.paper_id)
        .join(Announcement, Announcement.id == Screening.announcement_id)
        .where(Announcement.announce_date >= cutoff, Announcement.announce_date <= today.isoformat())
    ).all()
    by_day: dict[str, dict[int, tuple[Screening, int]]] = {}
    for screening, paper, announcement in rows:
        relevance = screening.score if screening.score is not None else shown_relevance(screening.rank_similarity)
        daily = by_day.setdefault(announcement.announce_date, {})
        previous = daily.get(paper.id)
        if previous is None or (relevance, screening.score is not None, screening.id) > (
            previous[1],
            previous[0].score is not None,
            previous[0].id,
        ):
            daily[paper.id] = (screening, relevance)
    return {
        screening.id
        for entries in by_day.values()
        for screening, _ in sorted(entries.values(), key=lambda item: (-item[1], item[0].score is None, -item[0].id))[
            :10
        ]
    }


def _timestamp(now: datetime) -> str:
    return now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
