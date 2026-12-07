"""Persist announcement listings and the papers they contain."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, timedelta
from typing import Literal, cast

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv import ArxivSource, ArxivUnavailable, ListingItem, PaperMeta
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Paper,
    PaperVersion,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Setting,
    Verdict,
)
from arxiv_scrubber.domain.arxiv_calendar import expected_publication_at
from arxiv_scrubber.domain.schedule import (
    expected_announce_date,
    is_announce_day,
    previous_announce_date,
    scheduled_announce_at,
    submission_window,
)
from arxiv_scrubber.services.schedule import next_run_time

_LOG = logging.getLogger("arxiv_scrubber")
_NO_ANNOUNCEMENT_AFTER = timedelta(hours=4)
_NO_ANNOUNCEMENT_RETRY_AFTER = timedelta(hours=6)
_BACKFILL_DATES = 5


def poll_announcements(session: Session, source: ArxivSource, now: datetime) -> None:
    """Fetch each subscribed category (and each method category once a method is listed); queue new listings."""
    expected = expected_announce_date(now)
    now = now.astimezone(UTC)
    categories = list(session.scalars(select(ProfileCategory.category)))
    if session.scalar(select(ProfileTopic.id).where(ProfileTopic.kind == "method").limit(1)) is not None:
        categories += session.scalars(select(ProfileMethodCategory.category))
    for category in sorted(set(categories)):
        try:
            listing = source.fetch_listing(category)
        except ArxivUnavailable as error:
            _record_unavailable(session, expected.isoformat(), category, str(error), now)
            continue
        if listing.items:
            _record_listing(session, category, listing.announce_date.isoformat(), listing.items, now)
        if now >= scheduled_announce_at(expected) + _NO_ANNOUNCEMENT_AFTER:
            list_period = getattr(source, "list_period", None)
            if list_period is not None:
                _backfill_missed_dates(session, source, category, expected, now)


def ingest_announcement(session: Session, announcement_id: int, items: list[ListingItem], now: datetime) -> None:
    """Store a listing's papers, versions, and announcement links idempotently."""
    announcement = session.get(Announcement, announcement_id)
    if announcement is None:
        raise ValueError("announcement not found")
    timestamp = _iso(now)
    for item in items:
        paper = session.scalar(select(Paper).where(Paper.arxiv_id == item.arxiv_id))
        if paper is None:
            paper = Paper(
                arxiv_id=item.arxiv_id,
                latest_version=item.version,
                title=item.title,
                abstract=item.abstract,
                authors=json.dumps(item.authors, separators=(",", ":")),
                categories=json.dumps(item.categories, separators=(",", ":")),
                submitted_at=None,
                created_at=timestamp,
                updated_at=timestamp,
            )
            session.add(paper)
            session.flush()
        else:
            if item.version >= paper.latest_version:
                paper.latest_version = item.version
                paper.title = item.title
                paper.abstract = item.abstract
                paper.authors = json.dumps(item.authors, separators=(",", ":"))
                paper.categories = json.dumps(item.categories, separators=(",", ":"))
                paper.updated_at = timestamp

        version = session.scalar(
            select(PaperVersion).where(PaperVersion.paper_id == paper.id, PaperVersion.version == item.version)
        )
        if version is None:
            session.add(PaperVersion(paper_id=paper.id, version=item.version, created_at=timestamp))
        if item.kind == "replaced":
            session.execute(
                update(Verdict)
                .where(
                    Verdict.stale_reason.is_(None),
                    Verdict.paper_version_id.in_(
                        select(PaperVersion.id).where(
                            PaperVersion.paper_id == paper.id, PaperVersion.version < item.version
                        )
                    ),
                )
                .values(stale_reason="new_version")
            )

        link = session.get(AnnouncementPaper, (announcement.id, paper.id))
        if link is None:
            session.add(AnnouncementPaper(announcement_id=announcement.id, paper_id=paper.id, kind=item.kind))
        else:
            link.kind = item.kind

    settings = session.get(Setting, 1)
    run_time = (
        next_run_time(settings, expected_publication_at(date.fromisoformat(announcement.announce_date)))
        if settings is not None
        else None
    )
    screen_job = enqueue(
        session,
        "screen",
        {"announcement_id": announcement.id},
        idempotency_key=f"screen:announcement:{announcement.id}",
        run_at=now if run_time is None else max(run_time, now),
    )
    if screen_job is not None and run_time is not None:
        screen_job.scheduled_for = _iso(run_time)
    _LOG.info("announcement ingested", extra={"announcement": announcement.id, "paper_count": len(items)})


def listing_item_payload(item: ListingItem) -> dict[str, object]:
    """Turn an adapter item into a durable job payload without changing its fields."""
    return {
        "arxiv_id": item.arxiv_id,
        "version": item.version,
        "kind": item.kind,
        "title": item.title,
        "abstract": item.abstract,
        "authors": item.authors,
        "categories": item.categories,
    }


def listing_item_from_payload(payload: dict[str, object]) -> ListingItem:
    """Restore an adapter item previously saved in an ingest job payload."""
    version = payload.get("version")
    if not isinstance(version, int):
        raise ValueError("listing item version must be an integer")
    kind = _required_string(payload, "kind")
    if kind not in {"new", "cross", "replaced"}:
        raise ValueError("listing item kind is invalid")
    return ListingItem(
        arxiv_id=_required_string(payload, "arxiv_id"),
        version=version,
        kind=cast(Literal["new", "cross", "replaced"], kind),
        title=_required_string(payload, "title"),
        abstract=_required_string(payload, "abstract"),
        authors=_required_strings(payload, "authors"),
        categories=_required_strings(payload, "categories"),
    )


def _record_listing(
    session: Session, category: str, announce_date: str, items: list[ListingItem], now: datetime
) -> None:
    announcement = session.scalar(
        select(Announcement).where(Announcement.announce_date == announce_date, Announcement.category == category)
    )
    enqueue_ingest = announcement is None
    if announcement is None:
        announcement = Announcement(
            announce_date=announce_date,
            category=category,
            source="rss",
            status="processing",
            attempts=0,
            last_error=None,
            published_at=_iso(now),
            ready_at=None,
            created_at=_iso(now),
        )
        session.add(announcement)
        session.flush()
    elif announcement.status in {"unavailable", "no_announcement"}:
        announcement.status = "processing"
        announcement.last_error = None
        enqueue_ingest = True

    if enqueue_ingest:
        enqueue(
            session,
            "ingest_announcement",
            {"announcement_id": announcement.id, "items": [listing_item_payload(item) for item in items]},
            idempotency_key=f"ingest:{announce_date}:{category}",
            run_at=now,
        )


def _record_unavailable(session: Session, announce_date: str, category: str, error: str, now: datetime) -> None:
    announcement = session.scalar(
        select(Announcement).where(Announcement.announce_date == announce_date, Announcement.category == category)
    )
    if announcement is None:
        session.add(
            Announcement(
                announce_date=announce_date,
                category=category,
                source="rss",
                status="unavailable",
                attempts=1,
                last_error=error,
                published_at=None,
                ready_at=None,
                created_at=_iso(now),
            )
        )
    elif announcement.status == "unavailable":
        announcement.attempts += 1
        announcement.last_error = error


def _record_no_announcement(session: Session, announce_date: str, category: str, now: datetime) -> None:
    announcement = session.scalar(
        select(Announcement).where(Announcement.announce_date == announce_date, Announcement.category == category)
    )
    if announcement is None:
        session.add(
            Announcement(
                announce_date=announce_date,
                category=category,
                source="backfill",
                status="no_announcement",
                attempts=0,
                last_error=None,
                published_at=None,
                ready_at=None,
                created_at=_iso(now),
            )
        )
    elif announcement.status in {"unavailable", "no_announcement"}:
        announcement.status = "no_announcement"
        announcement.last_error = None


def _backfill_missed_dates(session: Session, source: ArxivSource, category: str, expected: date, now: datetime) -> None:
    """Restore recent listing dates that RSS cannot represent once their feed has rolled over."""
    for announce_date in _recent_announce_dates(expected):
        if now < scheduled_announce_at(announce_date) + _NO_ANNOUNCEMENT_AFTER:
            continue
        existing = session.scalar(
            select(Announcement).where(
                Announcement.announce_date == announce_date.isoformat(), Announcement.category == category
            )
        )
        if existing is not None and existing.status in {"ready", "processing", "pending"}:
            continue
        if existing is not None and existing.status == "no_announcement":
            recorded_at = datetime.fromisoformat(existing.created_at.replace("Z", "+00:00"))
            if now < recorded_at + _NO_ANNOUNCEMENT_RETRY_AFTER:
                continue
        start, end = submission_window(announce_date)
        try:
            papers = [
                _backfill_item(paper)
                for paper in source.list_period(category, start.date(), end.date())
                if paper.submitted_at is not None and start <= paper.submitted_at.astimezone(UTC) < end
            ]
        except ArxivUnavailable as error:
            _record_unavailable(session, announce_date.isoformat(), category, str(error), now)
            continue
        if papers:
            _record_backfill(session, category, announce_date.isoformat(), papers, now)
        else:
            _record_no_announcement(session, announce_date.isoformat(), category, now)


def _recent_announce_dates(last_date: date) -> list[date]:
    dates: list[date] = []
    current = last_date
    while len(dates) < _BACKFILL_DATES:
        if is_announce_day(current):
            dates.append(current)
        current = previous_announce_date(current)
    return list(reversed(dates))


def _backfill_item(paper: PaperMeta) -> ListingItem:
    return ListingItem(
        arxiv_id=paper.arxiv_id,
        version=paper.version,
        kind="new",
        title=paper.title,
        abstract=paper.abstract,
        authors=paper.authors,
        categories=paper.categories,
    )


def _record_backfill(
    session: Session, category: str, announce_date: str, items: list[ListingItem], now: datetime
) -> None:
    _record_listing(session, category, announce_date, items, now)
    announcement = session.scalar(
        select(Announcement).where(Announcement.announce_date == announce_date, Announcement.category == category)
    )
    if announcement is not None:
        announcement.source = "backfill"


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _required_string(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise ValueError(f"listing item {key} must be a string")
    return value


def _required_strings(payload: dict[str, object], key: str) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"listing item {key} must be a list of strings")
    return value
