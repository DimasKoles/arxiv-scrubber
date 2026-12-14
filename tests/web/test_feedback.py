"""Feedback marks, missed reports, and quality figures (AC-13, AC-13b)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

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

from .web_helpers import csrf_from


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _paper(number: int) -> Paper:
    stamp = _stamp()
    return Paper(
        arxiv_id=f"2611.{number:05d}",
        latest_version=1,
        title=f"Paper {number}",
        abstract="Abstract",
        authors='["A. Researcher"]',
        categories='["astro-ph.CO"]',
        submitted_at=stamp,
        created_at=stamp,
        updated_at=stamp,
    )


def _screening(paper_id: int, announcement_id: int, score: int) -> Screening:
    stamp = _stamp()
    return Screening(
        paper_id=paper_id,
        announcement_id=announcement_id,
        search_id=None,
        paper_version=1,
        rank_similarity=score / 100,
        score=score,
        reason=None,
        status="scored",
        created_at=stamp,
        updated_at=stamp,
    )


def _screening_fixture(sessions: sessionmaker[Session]) -> tuple[int, int]:
    stamp = _stamp()
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date=date.today().isoformat(),
            category="astro-ph.CO",
            status="ready",
            attempts=0,
            last_error=None,
            published_at=stamp,
            ready_at=stamp,
            created_at=stamp,
        )
        paper = _paper(1)
        session.add_all((announcement, paper))
        session.flush()
        screening = _screening(paper.id, announcement.id, 91)
        session.add(screening)
        session.flush()
        return screening.id, paper.id


def _verdict_fixture(sessions: sessionmaker[Session], paper_id: int) -> int:
    stamp = _stamp()
    with sessions.begin() as session:
        claim = Claim(
            text="The effect vanishes below T.",
            source="manual",
            source_ref=None,
            created_at=stamp,
            updated_at=stamp,
            deleted_at=None,
        )
        version = PaperVersion(paper_id=paper_id, version=1, created_at=stamp)
        session.add_all((claim, version))
        session.flush()
        verdict = Verdict(
            paper_version_id=version.id,
            claim_id=claim.id,
            verdict="supports",
            quote="The effect vanishes below T.",
            explanation=None,
            model="test",
            stale_reason=None,
            created_at=stamp,
        )
        session.add(verdict)
        session.flush()
        return verdict.id


def _post(client: TestClient, path: str, data: dict[str, str]) -> object:
    token = csrf_from(client, "/feedback")
    return client.post(path, data={"csrf_token": token, **data}, headers={"HX-Request": "true"})


def test_screening_feedback_replaces_and_undoes_in_an_htmx_fragment(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    screening_id, _ = _screening_fixture(sessions)

    relevant = _post(signed_in, f"/screenings/{screening_id}/feedback", {"mark": "relevant"})
    replaced = _post(signed_in, f"/screenings/{screening_id}/feedback", {"mark": "not_relevant"})
    undone = _post(signed_in, f"/screenings/{screening_id}/feedback/delete", {})

    assert relevant.status_code == replaced.status_code == undone.status_code == 200
    assert 'id="feedback-screening-' in relevant.text
    assert "Undo" in relevant.text
    assert 'aria-pressed="true"' in replaced.text
    assert 'class="feedback-choice is-selected"' in replaced.text
    assert '<span class="feedback-choice-check" aria-hidden="true">✓</span>' in replaced.text
    with sessions() as session:
        assert session.scalars(select(Feedback).where(Feedback.screening_id == screening_id)).all() == []


def test_verdict_feedback_is_saved_in_its_own_htmx_fragment(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _, paper_id = _screening_fixture(sessions)
    verdict_id = _verdict_fixture(sessions, paper_id)

    response = _post(signed_in, f"/verdicts/{verdict_id}/feedback", {"mark": "agree"})

    assert response.status_code == 200
    assert f'id="feedback-verdict-{verdict_id}"' in response.text
    assert 'class="feedback-choice is-selected"' in response.text
    assert '<span class="feedback-choice-check" aria-hidden="true">✓</span>' in response.text
    with sessions() as session:
        feedback = session.scalar(select(Feedback).where(Feedback.verdict_id == verdict_id))
        assert feedback is not None
        assert feedback.mark == "agree"


def test_missed_report_is_validated_and_listed(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    invalid = _post(signed_in, "/feedback/missed", {"arxiv_id": "not-an-identifier", "note": "Interesting"})
    saved = _post(signed_in, "/feedback/missed", {"arxiv_id": "2611.00001v2", "note": "Interesting"})

    assert invalid.status_code == 422
    assert "identifier not valid" in invalid.text
    assert saved.status_code == 200
    assert "Missed paper reported" in saved.text
    assert "2611.00001" in saved.text
    with sessions() as session:
        report = session.scalar(select(MissedReport))
        assert report is not None
        assert report.arxiv_id == "2611.00001"


def test_feedback_page_shows_quality_figures_and_an_empty_state(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    empty = signed_in.get("/feedback")
    assert empty.status_code == 200
    assert "Mark digest entries to tune ranking" in empty.text
    assert empty.text.count("no data yet") == 2
    assert "Make one top-10 relevance mark in" in empty.text
    assert "Make one verdict mark on a paper page" in empty.text
    assert 'href="/digest/' not in empty.text
    assert 'href="/papers/' not in empty.text

    screening_id, paper_id = _screening_fixture(sessions)
    verdict_id = _verdict_fixture(sessions, paper_id)
    _post(signed_in, f"/screenings/{screening_id}/feedback", {"mark": "relevant"})
    _post(signed_in, f"/verdicts/{verdict_id}/feedback", {"mark": "agree"})
    _post(signed_in, "/feedback/missed", {"arxiv_id": "2611.00002", "note": "Found elsewhere"})

    with sessions.begin() as session:
        announcement = session.scalar(
            select(Announcement).where(Announcement.announce_date == date.today().isoformat())
        )
        assert announcement is not None
        for number in range(2, 12):
            paper = _paper(number)
            session.add(paper)
            session.flush()
            screening = _screening(paper.id, announcement.id, 100 - number)
            session.add(screening)
            session.flush()
            session.add(
                Feedback(
                    screening_id=screening.id,
                    verdict_id=None,
                    paper_id=paper.id,
                    mark="relevant" if number < 11 else "not_relevant",
                    created_at=_stamp(),
                )
            )
        old_announcement = Announcement(
            announce_date=(date.today() - timedelta(days=29)).isoformat(),
            category="cs.AI",
            status="ready",
            attempts=0,
            last_error=None,
            published_at=_stamp(),
            ready_at=_stamp(),
            created_at=_stamp(),
        )
        old_paper = _paper(12)
        session.add_all((old_announcement, old_paper))
        session.flush()
        old_screening = _screening(old_paper.id, old_announcement.id, 100)
        session.add(old_screening)
        session.flush()
        session.add(
            Feedback(
                screening_id=old_screening.id,
                verdict_id=None,
                paper_id=old_paper.id,
                mark="not_relevant",
                created_at=_stamp(),
            )
        )

    page = signed_in.get("/feedback")

    assert "Precision top-10: 10/10 (100%)" in page.text
    assert "Agreement with verdicts: 1/1 (100%)" in page.text
    assert "Missed papers this month: 1" in page.text
    assert "Paper 1" in page.text
    assert "The effect vanishes below T." in page.text
    assert "Make one top-10 relevance mark in" not in page.text
    assert "Make one verdict mark in" not in page.text


def test_feedback_page_links_to_the_latest_ready_digest_and_a_verdict_paper(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date="2026-12-11",
            category="astro-ph.CO",
            status="ready",
            attempts=0,
            last_error=None,
            published_at=_stamp(),
            ready_at=_stamp(),
            created_at=_stamp(),
        )
        paper = _paper(20)
        claim = Claim(
            text="The effect vanishes below T.",
            source="manual",
            source_ref=None,
            created_at=_stamp(),
            updated_at=_stamp(),
            deleted_at=None,
        )
        session.add_all((announcement, paper, claim))
        session.flush()
        session.add(_screening(paper.id, announcement.id, 91))
        version = PaperVersion(paper_id=paper.id, version=1, created_at=_stamp())
        session.add(version)
        session.flush()
        verdict = Verdict(
            paper_version_id=version.id,
            claim_id=claim.id,
            verdict="supports",
            quote="The effect vanishes below T.",
            explanation=None,
            model="test",
            stale_reason=None,
            created_at=_stamp(),
        )
        session.add(verdict)
        session.flush()
        paper_id, verdict_id = paper.id, verdict.id

    page = signed_in.get("/feedback")

    assert page.status_code == 200
    assert 'href="/digest/2026-12-11"' in page.text
    assert f'href="/papers/{paper_id}#verdict-{verdict_id}"' in page.text
