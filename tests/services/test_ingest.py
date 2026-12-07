"""Tests for polling and ingesting arXiv announcements."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv import ArxivUnavailable, Listing, ListingItem, PaperMeta, RecordedArxivSource
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import complete, enqueue
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Claim,
    Job,
    Paper,
    PaperVersion,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Verdict,
)
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.ingest import (
    ingest_announcement,
    listing_item_from_payload,
    listing_item_payload,
    poll_announcements,
)

NOW = datetime(2026, 1, 2, 6, 0, tzinfo=UTC)
LISTING_DATE = date(2026, 1, 2)
FIXTURES = Path(__file__).parents[1] / "fixtures" / "arxiv"
ITEM = ListingItem(
    arxiv_id="2601.00001",
    version=2,
    kind="replaced",
    title="Updated paper",
    abstract="An updated abstract.",
    authors=["Ada Lovelace"],
    categories=["cs.AI"],
)


class ListingSource:
    def __init__(self, listings: list[Listing | Exception]) -> None:
        self._listings = listings

    def fetch_listing(self, _: str) -> Listing:
        result = self._listings.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def list_period(self, _: str, __: date, ___: date) -> list[PaperMeta]:
        return []


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    return session_factory(make_engine(tmp_path / DATABASE_FILENAME))


def _listing(*items: ListingItem, announce_date: date = LISTING_DATE) -> Listing:
    return Listing(announce_date=announce_date, items=list(items))


def _subscribe(session: Session, category: str = "cs.AI") -> None:
    session.add(ProfileCategory(category=category, created_at="2026-01-01T00:00:00Z"))


def test_poll_creates_one_processing_announcement_and_ingest_job(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = RecordedArxivSource(FIXTURES)
    now = datetime(2026, 11, 26, 4, 0, tzinfo=UTC)
    with sessions.begin() as session:
        _subscribe(session)
        poll_announcements(session, source, now)
        poll_announcements(session, source, now)

    with sessions() as session:
        announcements = session.scalars(select(Announcement)).all()
        jobs = session.scalars(select(Job).where(Job.type == "ingest_announcement")).all()
    assert [(item.announce_date, item.category, item.status) for item in announcements] == [
        ("2026-11-26", "cs.AI", "processing")
    ]
    assert len(jobs) == 1
    assert json.loads(jobs[0].payload)["items"][0]["arxiv_id"] == "2611.33160"


class RecordingSource:
    def __init__(self) -> None:
        self.categories: list[str] = []

    def fetch_listing(self, category: str) -> Listing:
        self.categories.append(category)
        return _listing()

    def list_period(self, _: str, __: date, ___: date) -> list[PaperMeta]:
        return []


def test_poll_fetches_method_categories_only_when_the_profile_lists_a_method(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    now = datetime(2026, 11, 26, 6, 0, tzinfo=UTC)
    stamp = "2026-01-01T00:00:00Z"
    with sessions.begin() as session:
        _subscribe(session)
        session.add(ProfileMethodCategory(category="stat.ME", created_at=stamp))
        without_methods = RecordingSource()
        poll_announcements(session, without_methods, now)
        session.add(ProfileTopic(kind="method", text="MCMC", created_at=stamp, updated_at=stamp))
        with_methods = RecordingSource()
        poll_announcements(session, with_methods, now)

    assert without_methods.categories == ["cs.AI"]
    assert with_methods.categories == ["cs.AI", "stat.ME"]


def test_poll_ignores_an_empty_listing_before_the_no_announcement_window(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = RecordedArxivSource(FIXTURES)
    now = datetime(2026, 11, 26, 1, 1, tzinfo=UTC)
    with sessions.begin() as session:
        _subscribe(session, "empty")
        poll_announcements(session, source, now)

    with sessions() as session:
        announcements = session.scalars(select(Announcement)).all()
        ingest_jobs = session.scalars(select(Job).where(Job.type == "ingest_announcement")).all()
    assert announcements == []
    assert ingest_jobs == []


def test_poll_records_no_announcement_for_expected_date_after_an_empty_listing(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = RecordedArxivSource(FIXTURES)
    now = datetime(2026, 11, 29, 6, 0, tzinfo=UTC)
    with sessions.begin() as session:
        _subscribe(session, "empty")
        poll_announcements(session, source, now)

    with sessions() as session:
        announcements = session.scalars(select(Announcement)).all()
        ingest_jobs = session.scalars(select(Job).where(Job.type == "ingest_announcement")).all()
    assert [(item.announce_date, item.category, item.status) for item in announcements] == [
        ("2026-11-23", "empty", "no_announcement"),
        ("2026-11-24", "empty", "no_announcement"),
        ("2026-11-25", "empty", "no_announcement"),
        ("2026-11-26", "empty", "no_announcement"),
        ("2026-11-27", "empty", "no_announcement"),
    ]
    assert ingest_jobs == []


def test_poll_backfills_missed_days_when_the_current_rss_listing_is_available(tmp_path: Path) -> None:
    class BackfillSource:
        def __init__(self) -> None:
            self.periods: list[tuple[str, date, date]] = []

        def fetch_listing(self, _: str) -> Listing:
            return _listing(ITEM, announce_date=date(2026, 12, 4))

        def list_period(self, category: str, start: date, end: date) -> list[PaperMeta]:
            self.periods.append((category, start, end))
            return [
                PaperMeta(
                    arxiv_id=f"{end:%y%m}.{end.day:05d}",
                    version=1,
                    title="Recovered paper",
                    abstract="Recovered from export API.",
                    authors=["Ada Lovelace"],
                    categories=[category],
                    submitted_at=datetime.combine(start, datetime.min.time(), tzinfo=UTC) + timedelta(hours=20),
                )
            ]

    sessions = _sessions(tmp_path)
    source = BackfillSource()
    with sessions.begin() as session:
        _subscribe(session, "astro-ph.CO")
        poll_announcements(session, source, datetime(2026, 12, 6, 6, 0, tzinfo=UTC))

    with sessions() as session:
        announcements = session.scalars(select(Announcement).order_by(Announcement.announce_date)).all()
        jobs = session.scalars(select(Job).where(Job.type == "ingest_announcement")).all()
    assert [(item.announce_date, item.source, item.status) for item in announcements] == [
        ("2026-11-30", "backfill", "processing"),
        ("2026-12-01", "backfill", "processing"),
        ("2026-12-02", "backfill", "processing"),
        ("2026-12-03", "backfill", "processing"),
        ("2026-12-04", "rss", "processing"),
    ]
    assert len(jobs) == 5
    assert source.periods[-1] == ("astro-ph.CO", date(2026, 12, 1), date(2026, 12, 2))


def test_poll_recovers_an_outage_with_the_recorded_source_and_current_friday_rss(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = RecordedArxivSource(FIXTURES)
    with sessions.begin() as session:
        _subscribe(session, "astro-ph.CO")
        poll_announcements(session, source, datetime(2026, 11, 28, 6, 0, tzinfo=UTC))

    with sessions() as session:
        announcements = session.scalars(select(Announcement).order_by(Announcement.announce_date)).all()
    assert [(item.announce_date, item.source, item.status) for item in announcements] == [
        ("2026-11-23", "backfill", "no_announcement"),
        ("2026-11-24", "backfill", "no_announcement"),
        ("2026-11-25", "backfill", "processing"),
        ("2026-11-26", "backfill", "processing"),
        ("2026-11-27", "rss", "processing"),
    ]


def test_poll_records_no_announcement_only_after_an_empty_backfill(tmp_path: Path) -> None:
    class EmptyBackfillSource:
        def fetch_listing(self, _: str) -> Listing:
            return _listing(announce_date=date(2026, 12, 3))

        def list_period(self, _: str, __: date, ___: date) -> list[PaperMeta]:
            return []

    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _subscribe(session, "astro-ph.CO")
        poll_announcements(session, EmptyBackfillSource(), datetime(2026, 12, 6, 6, 0, tzinfo=UTC))

    with sessions() as session:
        friday = session.scalar(select(Announcement).where(Announcement.announce_date == "2026-12-04"))
    assert friday is not None
    assert friday.status == "no_announcement"


def test_poll_does_not_requery_a_recent_empty_backfill(tmp_path: Path) -> None:
    class EmptyBackfillSource:
        def __init__(self) -> None:
            self.period_calls = 0

        def fetch_listing(self, _: str) -> Listing:
            return _listing(announce_date=date(2026, 12, 3))

        def list_period(self, _: str, __: date, ___: date) -> list[PaperMeta]:
            self.period_calls += 1
            return []

    sessions = _sessions(tmp_path)
    source = EmptyBackfillSource()
    now = datetime(2026, 12, 6, 6, 0, tzinfo=UTC)
    with sessions.begin() as session:
        _subscribe(session, "astro-ph.CO")
        poll_announcements(session, source, now)
        first_calls = source.period_calls
        poll_announcements(session, source, now + timedelta(minutes=30))

    assert first_calls == 5
    assert source.period_calls == first_calls


def test_poll_does_not_requeue_an_announcement_after_its_ingest_job_completes(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = ListingSource([_listing(ITEM), _listing(ITEM)])
    with sessions.begin() as session:
        _subscribe(session)
        poll_announcements(session, source, NOW)

    with sessions.begin() as session:
        ingest_job = session.scalar(select(Job).where(Job.type == "ingest_announcement"))
        announcement = session.scalar(select(Announcement))
        assert ingest_job is not None
        assert announcement is not None
        ingest_announcement(session, announcement.id, [ITEM], NOW)
        complete(session, ingest_job)
        screen_job = session.scalar(select(Job).where(Job.type == "screen"))
        assert screen_job is not None
        complete(session, screen_job)

    with sessions.begin() as session:
        poll_announcements(session, source, NOW + timedelta(minutes=30))

    with sessions() as session:
        ingest_jobs = session.scalars(select(Job).where(Job.type == "ingest_announcement")).all()
        screen_jobs = session.scalars(select(Job).where(Job.type == "screen")).all()
    assert len(ingest_jobs) == 1
    assert len(screen_jobs) == 1


def test_poll_retries_unavailable_listing_and_keeps_it_when_a_newer_day_recovers(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    recovery_now = datetime(2026, 1, 5, 6, 0, tzinfo=UTC)
    source = ListingSource(
        [
            ArxivUnavailable("arXiv is unavailable"),
            ArxivUnavailable("arXiv is unavailable"),
            _listing(ITEM, announce_date=date(2026, 1, 5)),
        ]
    )
    with sessions.begin() as session:
        _subscribe(session)
        poll_announcements(session, source, NOW)
        poll_announcements(session, source, NOW + timedelta(minutes=30))
        poll_announcements(session, source, recovery_now)

    with sessions() as session:
        unavailable = session.scalar(select(Announcement).where(Announcement.announce_date == "2026-01-02"))
        recovered = session.scalar(select(Announcement).where(Announcement.announce_date == "2026-01-05"))
        job = session.scalar(select(Job).where(Job.type == "ingest_announcement"))
    assert unavailable is not None
    assert (unavailable.status, unavailable.attempts, unavailable.last_error) == ("no_announcement", 2, None)
    assert recovered is not None
    assert (recovered.status, recovered.attempts, recovered.last_error) == ("processing", 0, None)
    assert job is not None


def test_poll_marks_a_missing_listing_no_announcement_after_four_hours(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = ListingSource([_listing(announce_date=date(2026, 1, 1))])
    with sessions.begin() as session:
        _subscribe(session)
        poll_announcements(session, source, NOW)

    with sessions() as session:
        announcement = session.scalar(select(Announcement).where(Announcement.announce_date == "2026-01-02"))
    assert announcement is not None
    assert (announcement.announce_date, announcement.status) == ("2026-01-02", "no_announcement")


def test_ingest_refreshes_paper_marks_older_verdicts_stale_and_is_idempotent(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date="2026-01-02",
            category="cs.AI",
            status="processing",
            attempts=0,
            last_error=None,
            published_at=None,
            ready_at=None,
            created_at="2026-01-02T06:00:00Z",
        )
        paper = Paper(
            arxiv_id=ITEM.arxiv_id,
            latest_version=1,
            title="Original paper",
            abstract="Original abstract.",
            authors='["Ada Lovelace"]',
            categories='["cs.AI"]',
            submitted_at=None,
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
        )
        claim = Claim(
            text="A claim",
            source="manual",
            source_ref=None,
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
            deleted_at=None,
        )
        session.add_all([announcement, paper, claim])
        session.flush()
        version = PaperVersion(paper_id=paper.id, version=1, created_at="2026-01-01T00:00:00Z")
        session.add(version)
        session.flush()
        session.add(
            Verdict(
                paper_version_id=version.id,
                claim_id=claim.id,
                verdict="supports",
                quote="A supporting passage.",
                explanation=None,
                model="test",
                stale_reason=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        session.add(
            Verdict(
                paper_version_id=version.id,
                claim_id=claim.id,
                verdict="supports",
                quote="A supporting passage.",
                explanation=None,
                model="test",
                stale_reason="claim_changed",
                created_at="2026-01-01T00:00:00Z",
            )
        )
        job = enqueue(session, "ingest_announcement", {"announcement_id": announcement.id, "items": []})
        assert job is not None
        ingest_announcement(session, announcement.id, [ITEM], NOW)
        ingest_announcement(session, announcement.id, [ITEM], NOW)

    with sessions() as session:
        paper = session.scalar(select(Paper))
        versions = session.scalars(select(PaperVersion).order_by(PaperVersion.version)).all()
        verdicts = session.scalars(select(Verdict).order_by(Verdict.id)).all()
        links = session.scalars(select(AnnouncementPaper)).all()
        screen_jobs = session.scalars(select(Job).where(Job.type == "screen")).all()
    assert paper is not None
    assert (paper.latest_version, paper.title, paper.authors) == (2, "Updated paper", '["Ada Lovelace"]')
    assert [version.version for version in versions] == [1, 2]
    assert [verdict.stale_reason for verdict in verdicts] == ["new_version", "claim_changed"]
    assert [(link.paper_id, link.kind) for link in links] == [(paper.id, "replaced")]
    assert len(screen_jobs) == 1


def test_ingest_replay_of_an_older_version_does_not_overwrite_newer_paper_text(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    newer = ListingItem(
        arxiv_id=ITEM.arxiv_id,
        version=3,
        kind="replaced",
        title="Newest paper",
        abstract="Newest abstract.",
        authors=["Grace Hopper"],
        categories=["cs.AI", "cs.LG"],
    )
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date="2026-01-02",
            category="cs.AI",
            status="processing",
            attempts=0,
            last_error=None,
            published_at=None,
            ready_at=None,
            created_at="2026-01-02T06:00:00Z",
        )
        session.add(announcement)
        session.flush()
        ingest_announcement(session, announcement.id, [newer], NOW)
        ingest_announcement(session, announcement.id, [ITEM], NOW)

    with sessions() as session:
        paper = session.scalar(select(Paper))
    assert paper is not None
    assert (paper.latest_version, paper.title, paper.abstract, paper.authors, paper.categories) == (
        3,
        "Newest paper",
        "Newest abstract.",
        '["Grace Hopper"]',
        '["cs.AI","cs.LG"]',
    )


def test_ingest_cross_listed_paper_once_and_links_each_subscribed_announcement(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        first = Announcement(
            announce_date="2026-01-02",
            category="cs.AI",
            status="processing",
            attempts=0,
            last_error=None,
            published_at=None,
            ready_at=None,
            created_at="2026-01-02T06:00:00Z",
        )
        second = Announcement(
            announce_date="2026-01-02",
            category="cs.LG",
            status="processing",
            attempts=0,
            last_error=None,
            published_at=None,
            ready_at=None,
            created_at="2026-01-02T06:00:00Z",
        )
        session.add_all([first, second])
        session.flush()
        ingest_announcement(session, first.id, [ITEM], NOW)
        ingest_announcement(session, second.id, [ITEM], NOW)

    with sessions() as session:
        papers = session.scalars(select(Paper)).all()
        links = session.scalars(select(AnnouncementPaper).order_by(AnnouncementPaper.announcement_id)).all()
    assert len(papers) == 1
    assert [(link.announcement_id, link.paper_id) for link in links] == [
        (first.id, papers[0].id),
        (second.id, papers[0].id),
    ]


def test_listing_item_payload_round_trip_preserves_the_listing_item() -> None:
    assert listing_item_from_payload(listing_item_payload(ITEM)) == ITEM
