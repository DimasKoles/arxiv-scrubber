"""Overview read model tests: every counting rule on a hand-built dataset."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import fields
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Announcement,
    Claim,
    Feedback,
    Paper,
    PaperVersion,
    Review,
    Screening,
    Setting,
    Verdict,
)
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.overview import Counter, OverviewFilter
from arxiv_scrubber.services.overview import counters, papers_behind

TODAY = date(2026, 3, 15)
STAMP = "2026-03-01T00:00:00Z"


@pytest.fixture
def session(tmp_path: Path) -> Iterator[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions: sessionmaker[Session] = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=1,
                top_n=1,
                analysis_threshold=1,
                embedding_model="embed",
                profile_revision=0,
                updated_at=STAMP,
            )
        )
        session.commit()
        yield session


def _announcement(session: Session, day: str, category: str = "cs.AI") -> int:
    row = Announcement(announce_date=day, category=category, status="ready", attempts=0, created_at=STAMP)
    session.add(row)
    session.flush()
    return row.id


def _paper(
    session: Session,
    arxiv_id: str,
    *,
    versions: int = 1,
    categories: str = '["cs.AI"]',
    submitted_at: str | None = None,
) -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id,
        latest_version=versions,
        title=f"Title {arxiv_id}",
        abstract="abstract",
        authors="[]",
        categories=categories,
        submitted_at=submitted_at,
        created_at=STAMP,
        updated_at=STAMP,
    )
    session.add(paper)
    session.flush()
    for number in range(1, versions + 1):
        session.add(PaperVersion(paper_id=paper.id, version=number, created_at=STAMP))
    session.flush()
    return paper


def _screening(
    session: Session,
    paper: Paper,
    *,
    version: int = 1,
    announcement_id: int | None = None,
    review_id: int | None = None,
    group: str = "direct",
    score: int | None = 80,
    status: str = "scored",
) -> Screening:
    row = Screening(
        paper_id=paper.id,
        announcement_id=announcement_id,
        review_id=review_id,
        paper_version=version,
        rank_similarity=0.5,
        score=score,
        topic_score=score,
        method_score=score,
        grp=group,
        status=status,
        created_at=STAMP,
        updated_at=STAMP,
    )
    session.add(row)
    session.flush()
    return row


def _claim(session: Session, text: str, *, source: str = "manual", source_ref: str | None = None) -> Claim:
    claim = Claim(text=text, source=source, source_ref=source_ref, created_at=STAMP, updated_at=STAMP)
    session.add(claim)
    session.flush()
    return claim


def _verdict(
    session: Session,
    paper: Paper,
    claim: Claim,
    kind: str,
    *,
    version: int = 1,
    quote: str | None = "a quoted passage",
    stale_reason: str | None = None,
) -> Verdict:
    version_id = session.scalars(
        select(PaperVersion.id).where(PaperVersion.paper_id == paper.id, PaperVersion.version == version)
    ).one()
    verdict = Verdict(
        paper_version_id=version_id,
        claim_id=claim.id,
        verdict=kind,
        quote=quote,
        model="m",
        stale_reason=stale_reason,
        created_at=STAMP,
    )
    session.add(verdict)
    session.flush()
    return verdict


def _mark(session: Session, verdict: Verdict, mark: str = "disagree") -> Feedback:
    feedback = Feedback(verdict_id=verdict.id, paper_id=_paper_of(session, verdict), mark=mark, created_at=STAMP)
    session.add(feedback)
    session.flush()
    return feedback


def _paper_of(session: Session, verdict: Verdict) -> int:
    return session.get(PaperVersion, verdict.paper_version_id).paper_id  # type: ignore[union-attr]


def _count(session: Session, key: Counter, **filters: object) -> int:
    return getattr(counters(session, today=TODAY, filters=OverviewFilter(**filters)), key.value)  # type: ignore[arg-type]


def _titles(session: Session, key: Counter) -> list[str]:
    return [row.title for row in papers_behind(session, key, today=TODAY)]


def test_paper_in_two_announcements_a_review_and_two_versions_counts_once(session: Session) -> None:
    early, late = _announcement(session, "2026-03-02"), _announcement(session, "2026-03-05", "cs.LG")
    review = Review(period_start="2026-01-01", period_end="2026-02-01", status="done", created_at=STAMP)
    session.add(review)
    session.flush()
    paper = _paper(session, "2603.0001", versions=2, categories='["cs.AI","cs.LG"]')
    _screening(session, paper, version=1, announcement_id=early)
    _screening(session, paper, version=1, review_id=review.id)
    latest = _screening(session, paper, version=2, announcement_id=late, status="analysed")
    claim_out, claim_old, claim_disputed = (_claim(session, text) for text in ("out", "old", "disputed"))
    _verdict(session, paper, claim_out, "supports", version=1, stale_reason="new_version")
    _verdict(session, paper, claim_old, "extends", version=2, stale_reason="claim_changed")
    _mark(session, _verdict(session, paper, claim_disputed, "contradicts", version=2))
    session.commit()

    assert _count(session, Counter.SCREENED) == 1
    assert _count(session, Counter.RELATED_ALL) == 1
    assert _count(session, Counter.DEEPLY_ANALYSED) == 1
    row = papers_behind(session, Counter.RELATED_ALL, today=TODAY)[0]
    assert (row.version, row.day, row.score) == (2, "2026-03-02", 80)
    assert latest.paper_version == 2
    assert [_count(session, key) for key in (Counter.OUT_OF_DATE, Counter.EARLIER_WORDING, Counter.DISPUTED)] == [
        1,
        1,
        1,
    ]
    assert [_count(session, key) for key in (Counter.SUPPORTS, Counter.CONTRADICTS, Counter.EXTENDS)] == [0, 0, 0]
    out_row = papers_behind(session, Counter.OUT_OF_DATE, today=TODAY)[0]
    assert (out_row.claim, out_row.kind, out_row.verdict_version, out_row.version) == ("out", "out_of_date", 1, 2)


def test_newer_version_not_analysed_counts_older_verdicts_as_out_of_date(session: Session) -> None:
    paper = _paper(session, "2603.0002", versions=2)
    _screening(session, paper, version=1, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    _screening(session, paper, version=2, announcement_id=_announcement(session, "2026-03-04"))
    claim = _claim(session, "claim")
    _verdict(session, paper, claim, "supports", version=1, stale_reason="new_version")
    session.commit()

    assert _count(session, Counter.OUT_OF_DATE) == 1
    assert _count(session, Counter.SUPPORTS) == 0
    assert _count(session, Counter.DEEPLY_ANALYSED) == 0


def test_analysed_newer_version_supersedes_the_older_verdict(session: Session) -> None:
    paper = _paper(session, "2603.0003", versions=2)
    _screening(session, paper, version=2, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    claim = _claim(session, "claim")
    _verdict(session, paper, claim, "supports", version=1, stale_reason="new_version")
    _verdict(session, paper, claim, "contradicts", version=2)
    session.commit()

    assert [_count(session, key) for key in (Counter.OUT_OF_DATE, Counter.SUPPORTS, Counter.CONTRADICTS)] == [0, 0, 1]


def test_consequential_verdict_without_a_quote_counts_only_as_unclear(session: Session) -> None:
    paper = _paper(session, "2603.0004")
    _screening(session, paper, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    _verdict(session, paper, _claim(session, "no quote"), "supports", quote="")
    _verdict(session, paper, _claim(session, "blank quote"), "extends", quote="  ")
    _verdict(session, paper, _claim(session, "quoted"), "contradicts")
    session.commit()

    assert [
        _count(session, key) for key in (Counter.UNCLEAR, Counter.SUPPORTS, Counter.EXTENDS, Counter.CONTRADICTS)
    ] == [2, 0, 0, 1]
    assert {row.claim for row in papers_behind(session, Counter.UNCLEAR, today=TODAY)} == {"no quote", "blank quote"}


def test_removing_the_disagree_mark_returns_the_verdict_to_its_kind(session: Session) -> None:
    paper = _paper(session, "2603.0005")
    _screening(session, paper, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    verdict = _verdict(session, paper, _claim(session, "claim"), "contradicts")
    feedback = _mark(session, verdict)
    session.commit()

    assert (_count(session, Counter.CONTRADICTS), _count(session, Counter.DISPUTED)) == (0, 1)
    assert papers_behind(session, Counter.DISPUTED, today=TODAY)[0].quote == "a quoted passage"

    session.delete(feedback)
    session.commit()

    assert (_count(session, Counter.CONTRADICTS), _count(session, Counter.DISPUTED)) == (1, 0)


def test_agree_mark_does_not_dispute(session: Session) -> None:
    paper = _paper(session, "2603.0006")
    _screening(session, paper, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    _mark(session, _verdict(session, paper, _claim(session, "claim"), "supports"), "agree")
    session.commit()

    assert (_count(session, Counter.SUPPORTS), _count(session, Counter.DISPUTED)) == (1, 0)


def test_deleted_claim_verdicts_are_not_counted_anywhere(session: Session) -> None:
    paper = _paper(session, "2603.0007")
    _screening(session, paper, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    claim = _claim(session, "gone")
    _verdict(session, paper, claim, "supports")
    _verdict(session, paper, claim, "supports", stale_reason="claim_changed")
    claim.deleted_at = STAMP
    session.commit()

    result = counters(session, today=TODAY)
    assert (result.supports, result.earlier_wording, result.out_of_date, result.unclear, result.disputed) == (0,) * 5


def test_unrelated_verdicts_are_not_counted_as_findings(session: Session) -> None:
    paper = _paper(session, "2603.0008")
    _screening(session, paper, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    _mark(session, _verdict(session, paper, _claim(session, "claim"), "unrelated", quote=None))
    session.commit()

    result = counters(session, today=TODAY)
    assert (result.supports, result.contradicts, result.extends, result.unclear, result.disputed) == (0,) * 5


def test_a_current_unrelated_verdict_hides_an_older_stale_one(session: Session) -> None:
    paper = _paper(session, "2603.0020", versions=2)
    _screening(session, paper, version=2, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    moved_on = _claim(session, "moved on")
    _verdict(session, paper, moved_on, "supports", version=1, stale_reason="new_version")
    _verdict(session, paper, moved_on, "unrelated", version=2, quote=None)
    reworded = _claim(session, "reworded")
    _verdict(session, paper, reworded, "contradicts", version=2, stale_reason="claim_changed")
    _verdict(session, paper, reworded, "unrelated", version=2, quote=None)
    session.commit()

    result = counters(session, today=TODAY)
    assert (result.out_of_date, result.earlier_wording, result.supports, result.contradicts, result.unclear) == (0,) * 5
    assert _titles(session, Counter.OUT_OF_DATE) == _titles(session, Counter.EARLIER_WORDING) == []


def test_edited_claim_counts_only_the_verdict_for_its_current_wording(session: Session) -> None:
    paper = _paper(session, "2603.0009")
    _screening(session, paper, announcement_id=_announcement(session, "2026-03-03"), status="analysed")
    claim = _claim(session, "claim")
    _verdict(session, paper, claim, "supports", stale_reason="claim_changed")
    _verdict(session, paper, claim, "contradicts")
    session.commit()

    assert [_count(session, key) for key in (Counter.EARLIER_WORDING, Counter.SUPPORTS, Counter.CONTRADICTS)] == [
        0,
        0,
        1,
    ]


def test_related_and_related_otherwise_for_all_time_and_the_current_month(session: Session) -> None:
    for number, (day, group) in enumerate(
        [
            ("2026-03-02", "direct"),
            ("2026-02-27", "direct"),
            ("2026-03-10", "other"),
            ("2026-01-05", "other"),
            ("2026-03-11", "none"),
        ]
    ):
        paper = _paper(session, f"2603.01{number:02d}")
        _screening(session, paper, announcement_id=_announcement(session, day), group=group)
    session.commit()

    assert [
        _count(session, key)
        for key in (
            Counter.RELATED_ALL,
            Counter.RELATED_MONTH,
            Counter.RELATED_OTHERWISE_ALL,
            Counter.RELATED_OTHERWISE_MONTH,
            Counter.SCREENED,
        )
    ] == [2, 1, 2, 1, 5]


def test_an_initial_review_spreads_papers_over_their_own_days_in_the_researchers_time_zone(session: Session) -> None:
    session.get(Setting, 1).time_zone = "Pacific/Auckland"  # type: ignore[union-attr]
    review = Review(period_start="2025-01-01", period_end="2025-12-31", status="done", created_at=STAMP)
    session.add(review)
    session.flush()
    first = _paper(session, "2501.0001", submitted_at="2025-01-31T20:00:00Z")
    second = _paper(session, "2506.0001", submitted_at="2025-06-10T08:00:00Z")
    for paper in (first, second):
        _screening(session, paper, review_id=review.id)
    session.commit()

    rows = papers_behind(session, Counter.SCREENED, today=TODAY)

    assert [(row.arxiv_id, row.day) for row in rows] == [("2506.0001", "2025-06-10"), ("2501.0001", "2025-02-01")]
    assert _count(session, Counter.SCREENED, period_start=date(2025, 2, 1), period_end=date(2025, 2, 28)) == 1
    assert _count(session, Counter.RELATED_MONTH) == 0


def test_papers_not_judged_are_not_screened(session: Session) -> None:
    paper = _paper(session, "2603.0200")
    _screening(session, paper, announcement_id=_announcement(session, "2026-03-03"), score=None, status="ranked")
    session.commit()

    assert _count(session, Counter.SCREENED) == 0


def test_own_papers_are_the_distinct_papers_of_own_paper_claims(session: Session) -> None:
    _paper(session, "2001.00001")
    _claim(session, "first", source="own_paper", source_ref="2001.00001")
    _claim(session, "second", source="own_paper", source_ref="2001.00001")
    _claim(session, "unknown paper", source="own_paper", source_ref="2002.00002")
    deleted = _claim(session, "deleted", source="own_paper", source_ref="2003.00003")
    deleted.deleted_at = STAMP
    _claim(session, "typed in", source="manual")
    session.commit()

    rows = papers_behind(session, Counter.OWN_PAPERS, today=TODAY)

    assert _count(session, Counter.OWN_PAPERS) == 2
    assert [(row.arxiv_id, row.title) for row in rows] == [
        ("2001.00001", "Title 2001.00001"),
        ("2002.00002", "2002.00002"),
    ]


def test_filters_limit_papers_by_period_category_and_claim(session: Session) -> None:
    claim_a, claim_b = _claim(session, "a"), _claim(session, "b")
    for number, (day, categories) in enumerate(
        [("2026-03-02", '["cs.AI"]'), ("2026-03-09", '["cs.LG","cs.AI"]'), ("2026-02-02", '["cs.LG"]')]
    ):
        paper = _paper(session, f"2603.03{number:02d}", categories=categories)
        _screening(session, paper, announcement_id=_announcement(session, day), status="analysed")
        _verdict(session, paper, claim_a, "supports")
        _verdict(session, paper, claim_b, "extends")
    session.commit()

    assert _count(session, Counter.SCREENED, category="cs.LG") == 2
    assert _count(session, Counter.SCREENED, period_start=date(2026, 3, 1), period_end=date(2026, 3, 5)) == 1
    assert _count(session, Counter.SCREENED, category="cs.LG", period_start=date(2026, 3, 1)) == 1
    assert (
        _count(session, Counter.SUPPORTS, claim_id=claim_a.id),
        _count(session, Counter.EXTENDS, claim_id=claim_a.id),
    ) == (3, 0)
    assert _count(session, Counter.SCREENED, claim_id=claim_a.id) == 3


def test_every_counter_equals_the_length_of_the_list_behind_it(session: Session) -> None:
    claims = [_claim(session, f"claim {n}") for n in range(3)]
    _claim(session, "own", source="own_paper", source_ref="2001.00001")
    kinds = ["supports", "contradicts", "extends", "unclear", "unrelated"]
    for number in range(12):
        paper = _paper(session, f"2603.04{number:02d}", versions=1 + number % 2)
        announcement = _announcement(session, f"2026-0{1 + number % 3}-{10 + number:02d}")
        group = ("direct", "other", "none")[number % 3]
        _screening(
            session,
            paper,
            version=paper.latest_version,
            announcement_id=announcement,
            group=group,
            status="analysed" if number % 2 else "scored",
        )
        for position, claim in enumerate(claims):
            kind = kinds[(number + position) % len(kinds)]
            stale = (None, "new_version", "claim_changed")[(number + position) % 3]
            verdict = _verdict(
                session, paper, claim, kind, quote="" if number % 4 == 0 else "quote", stale_reason=stale
            )
            if (number + position) % 5 == 0:
                _mark(session, verdict)
    session.commit()

    for filters in (
        OverviewFilter(),
        OverviewFilter(category="cs.AI", claim_id=claims[0].id),
        OverviewFilter(period_start=date(2026, 2, 1)),
    ):
        result = counters(session, today=TODAY, filters=filters)
        for field in fields(result):
            key = Counter(field.name)
            assert getattr(result, field.name) == len(papers_behind(session, key, filters, today=TODAY)), (key, filters)
    assert sum(getattr(counters(session, today=TODAY), key.value) for key in Counter) > 0
