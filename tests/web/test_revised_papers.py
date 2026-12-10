"""Replaced papers are marked on digest, search, and review cards."""

from __future__ import annotations

from pathlib import Path

import pytest
from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from babel.support import Translations
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Paper,
    Review,
    Screening,
    Search,
)
from arxiv_scrubber.web import templating
from arxiv_scrubber.web.revision import original_month
from scripts.i18n import LOCALES

STAMP = "2026-12-08T06:00:00Z"
DAY = "2026-12-08"


def _catalog(tmp_path: Path, language: str) -> Translations:
    """Compile a catalog from its .po file, so the test does not depend on a built .mo file."""
    with (LOCALES / language / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale=language)
    target = tmp_path / "messages.mo"
    with target.open("wb") as output:
        write_mo(output, catalog)
    with target.open("rb") as compiled:
        return Translations(compiled)


def _paper(arxiv_id: str, title: str, version: int = 1) -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        latest_version=version,
        title=title,
        abstract="Abstract",
        authors="[]",
        categories='["astro-ph.CO"]',
        submitted_at=None,
        created_at=STAMP,
        updated_at=STAMP,
    )


def _screening(paper: Paper, version: int, **link: int | None) -> Screening:
    return Screening(
        paper_id=paper.id,
        paper_version=version,
        rank_similarity=0.8,
        score=80,
        topic_score=80,
        method_score=70,
        grp="direct",
        reason="Matches your research.",
        status="scored",
        created_at=STAMP,
        updated_at=STAMP,
        **link,
    )


def _seed_digest(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date=DAY,
            category="astro-ph.CO",
            status="ready",
            attempts=0,
            last_error=None,
            published_at=STAMP,
            ready_at=STAMP,
            created_at=STAMP,
        )
        revised = _paper("2510.14941", "Revised paper", version=2)
        fresh = _paper("2612.00001", "Fresh paper")
        session.add_all((announcement, revised, fresh))
        session.flush()
        session.add_all(
            (
                AnnouncementPaper(announcement_id=announcement.id, paper_id=revised.id, kind="replaced"),
                AnnouncementPaper(announcement_id=announcement.id, paper_id=fresh.id, kind="new"),
                _screening(revised, 2, announcement_id=announcement.id),
                _screening(fresh, 1, announcement_id=announcement.id),
            )
        )


@pytest.mark.parametrize(
    ("arxiv_id", "expected"),
    [("2510.14941", (2025, 10)), ("2601.06438", (2026, 1)), ("hep-th/9901001", (1999, 1)), ("2613.00001", None)],
)
def test_original_month_comes_from_the_arxiv_id(arxiv_id: str, expected: tuple[int, int] | None) -> None:
    month = original_month(arxiv_id)

    assert (None if month is None else (month.year, month.month)) == expected


def test_digest_marks_a_replaced_entry_with_its_version_and_original_month_but_not_a_new_one(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed_digest(sessions)

    text = signed_in.get(f"/digest/{DAY}").text

    assert text.count("updated version (v2)") == 1
    assert "originally submitted October 2025" in text
    assert "Revised paper" in text and "Fresh paper" in text


@pytest.mark.parametrize(
    ("language", "badge", "month"),
    [
        ("ru", "обновлённая версия (v2)", "октябрь 2025"),
        ("uk", "оновлена версія (v2)", "жовтень 2025"),
    ],
)
def test_digest_badge_is_translated(
    signed_in: TestClient,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    language: str,
    badge: str,
    month: str,
) -> None:
    translations = _catalog(tmp_path, language)
    monkeypatch.setattr(templating, "get_translations", lambda requested: translations)
    _seed_digest(sessions)

    text = signed_in.get(f"/digest/{DAY}", cookies={"lang": language}).text

    assert badge in text
    assert month in text


def test_search_and_review_mark_replaced_papers(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date=DAY,
            category="astro-ph.CO",
            status="ready",
            attempts=0,
            last_error=None,
            published_at=STAMP,
            ready_at=STAMP,
            created_at=STAMP,
        )
        search = Search(period_start="2025-10-01", period_end="2025-10-31", status="ready", created_at=STAMP)
        review = Review(
            period_start="2025-10-01",
            period_end="2025-10-31",
            status="done",
            estimate_papers=1,
            estimate_low_micros=1,
            estimate_high_micros=2,
            limit_micros=3,
            profile_fingerprint="profile",
            last_error=None,
            created_at=STAMP,
            started_at=STAMP,
            finished_at=STAMP,
        )
        revised = _paper("2510.14941", "Revised paper", version=2)
        fresh = _paper("2612.00001", "Fresh paper")
        session.add_all((announcement, search, review, revised, fresh))
        session.flush()
        session.add_all(
            (
                AnnouncementPaper(announcement_id=announcement.id, paper_id=revised.id, kind="replaced"),
                AnnouncementPaper(announcement_id=announcement.id, paper_id=fresh.id, kind="new"),
                _screening(revised, 2, search_id=search.id),
                _screening(fresh, 1, search_id=search.id),
                _screening(revised, 2, review_id=review.id),
                _screening(fresh, 1, review_id=review.id),
            )
        )
        search_id, review_id = search.id, review.id

    for url in (f"/search/{search_id}", f"/review/{review_id}"):
        text = signed_in.get(url).text
        assert "Revised paper" in text and "Fresh paper" in text, url
        assert text.count("updated version (v2)") == 1, url
        assert "originally submitted October 2025" in text, url
