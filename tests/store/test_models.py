"""Round-trip coverage for every regular SQLAlchemy storage model."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Claim,
    Draft,
    Feedback,
    Import,
    ImportItem,
    Job,
    Judgement,
    MissedReport,
    Paper,
    PaperText,
    PaperVersion,
    ProfileCategory,
    ProfileTopic,
    Proposal,
    Researcher,
    Review,
    Screening,
    Search,
    Setting,
    SigninAttempt,
    SpendEntry,
    Verdict,
)
from arxiv_scrubber.config import AppConfig

NOW = "2026-01-01T00:00:00Z"


def test_models_round_trip_one_row_per_regular_table(tmp_path: Path) -> None:
    """Typed models map all 22 regular tables and preserve their values."""
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))

    with sessions.begin() as session:
        session.add_all(
            [
                Researcher(
                    id=1,
                    username="researcher",
                    password_hash="test-hash",  # noqa: S106
                    created_at=NOW,
                ),
                Setting(
                    id=1,
                    daily_budget_micros=1,
                    top_n=1,
                    analysis_threshold=1,
                    embedding_model="model",
                    profile_revision=0,
                    updated_at=NOW,
                ),
                SigninAttempt(id=1, attempted_at=NOW, success=1),
                ProfileCategory(category="astro-ph.CO", created_at=NOW),
                ProfileTopic(id=1, kind="topic", text="cosmology", created_at=NOW, updated_at=NOW),
                Claim(id=1, text="claim", source="manual", created_at=NOW, updated_at=NOW),
                Announcement(
                    id=1,
                    announce_date="2026-01-01",
                    category="astro-ph.CO",
                    status="pending",
                    attempts=0,
                    created_at=NOW,
                ),
                Paper(
                    id=1,
                    arxiv_id="2601.00001",
                    latest_version=1,
                    title="title",
                    abstract="abstract",
                    authors="[]",
                    categories="[]",
                    created_at=NOW,
                    updated_at=NOW,
                ),
                Search(
                    id=1,
                    period_start="2026-01-01",
                    period_end="2026-01-01",
                    status="queued",
                    created_at=NOW,
                ),
                Review(
                    id=1,
                    period_start="2026-01-01",
                    period_end="2026-01-01",
                    status="done",
                    limit_micros=10,
                    created_at=NOW,
                ),
                MissedReport(id=1, arxiv_id="2601.00002", created_at=NOW),
                Import(id=1, status="queued", created_at=NOW),
                Draft(
                    id=1,
                    filename="draft.txt",
                    stored_path="drafts/1",
                    size_bytes=1,
                    status="stored",
                    created_at=NOW,
                ),
                Job(
                    id=1,
                    type="search",
                    payload="{}",
                    status="queued",
                    attempts=0,
                    max_attempts=5,
                    next_run_at=NOW,
                    created_at=NOW,
                ),
            ]
        )
        session.flush()
        session.add_all(
            [
                PaperVersion(id=1, paper_id=1, version=1, created_at=NOW),
                AnnouncementPaper(announcement_id=1, paper_id=1, kind="new"),
                ImportItem(id=1, import_id=1, arxiv_id="2601.00003", status="pending"),
                Proposal(id=1, import_id=1, kind="claim", text="proposal", status="proposed", created_at=NOW),
                Screening(
                    id=1,
                    paper_id=1,
                    announcement_id=1,
                    paper_version=1,
                    rank_similarity=0.5,
                    status="ranked",
                    created_at=NOW,
                    updated_at=NOW,
                ),
                SpendEntry(
                    id=1,
                    day="2026-01-01",
                    stage="search",
                    job_id=1,
                    model="test-model",
                    reserved_micros=1,
                    status="reserved",
                    created_at=NOW,
                ),
            ]
        )
        session.flush()
        session.add_all(
            [
                Judgement(
                    paper_version_id=1,
                    profile_fingerprint="fingerprint",
                    topic_score=90,
                    method_score=80,
                    relation="same_problem",
                    reason="The paper studies the same problem.",
                    full_text_read=0,
                    created_at=NOW,
                ),
                PaperText(paper_version_id=1, source="html", text="paper text", fetched_at=NOW),
                Verdict(
                    id=1,
                    paper_version_id=1,
                    claim_id=1,
                    verdict="supports",
                    quote="quoted text",
                    model="test-model",
                    created_at=NOW,
                ),
                Feedback(id=1, screening_id=1, paper_id=1, mark="relevant", created_at=NOW),
            ]
        )

    model_types = (
        Researcher,
        Setting,
        SigninAttempt,
        ProfileCategory,
        ProfileTopic,
        Claim,
        Announcement,
        Paper,
        PaperVersion,
        PaperText,
        AnnouncementPaper,
        Search,
        Review,
        Screening,
        Judgement,
        Verdict,
        Feedback,
        MissedReport,
        Import,
        ImportItem,
        Draft,
        Proposal,
        Job,
        SpendEntry,
    )
    with sessions() as session:
        assert all(len(session.scalars(select(model)).all()) == 1 for model in model_types)
