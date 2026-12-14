"""Research-claims page behaviour (AC-03 and AC-12)."""

from __future__ import annotations

from re import search

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    Claim,
    Job,
    Paper,
    PaperVersion,
    Researcher,
    Screening,
    Setting,
    Verdict,
)

from .web_helpers import csrf_from


def test_empty_claims_explain_what_a_claim_is_and_offer_import_paths(signed_in: TestClient) -> None:
    page = signed_in.get("/claims")

    assert "A research claim is a concise statement" in page.text
    assert "For example:" in page.text
    assert 'href="/imports/new"' in page.text and 'href="/drafts"' in page.text


def test_first_claim_requires_disclosure_acknowledgement(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/claims")

    response = signed_in.post("/claims", data={"csrf_token": token, "text": "My research result"})

    assert response.status_code == 422
    assert "Claim texts are sent to the external language-model provider" in response.text
    with sessions() as session:
        assert session.scalars(select(Claim)).all() == []
        assert session.get(Researcher, 1).claims_disclosure_ack_at is None  # type: ignore[union-attr]


def test_claim_disclosure_checkbox_is_labelled_by_the_consent_sentence(signed_in: TestClient) -> None:
    page = signed_in.get("/claims")

    assert 'id="disclosure_ack"' in page.text
    assert (
        'for="disclosure_ack">I understand that claim texts are sent to the external language-model provider'
        in page.text
    )
    assert 'data-field-help="claims_disclosure"' not in page.text


def test_acknowledged_first_claim_is_listed_and_removes_the_disclosure(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/claims")

    first = signed_in.post(
        "/claims",
        data={"csrf_token": token, "text": "First research result", "disclosure_ack": "yes"},
    )

    assert first.status_code == 200
    assert "First research result" in first.text
    assert "Claim texts are sent to the external language-model provider" not in first.text
    with sessions() as session:
        assert session.get(Researcher, 1).claims_disclosure_ack_at is not None  # type: ignore[union-attr]

    second = signed_in.post("/claims", data={"csrf_token": token, "text": "Second research result"})

    assert second.status_code == 200
    assert "First research result" in second.text
    assert "Second research result" in second.text
    assert "Claim texts are sent to the external language-model provider" not in second.text


def test_claim_must_not_exceed_1000_characters(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    token = csrf_from(signed_in, "/claims")

    response = signed_in.post("/claims", data={"csrf_token": token, "text": "x" * 1001, "disclosure_ack": "yes"})

    assert response.status_code == 422
    assert "at most 1000 characters" in response.text
    with sessions() as session:
        assert session.scalars(select(Claim)).all() == []


def test_claim_verdict_counts_link_to_the_matching_papers(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    signed_in.post(
        "/claims", data={"csrf_token": csrf_from(signed_in, "/claims"), "text": "Claim", "disclosure_ack": "yes"}
    )
    with sessions.begin() as session:
        claim = session.scalar(select(Claim))
        assert claim is not None
        announcement = Announcement(
            announce_date="2026-01-01",
            category="astro-ph.CO",
            status="ready",
            attempts=0,
            created_at="2026-01-01T00:00:00Z",
        )
        session.add(announcement)
        session.flush()
        for number, kind in enumerate(("supports", "contradicts", "extends"), start=1):
            paper = Paper(
                arxiv_id=f"2601.0000{number}",
                latest_version=1,
                title=f"{kind.title()} paper",
                abstract="Abstract",
                authors="[]",
                categories='["astro-ph.CO"]',
                submitted_at=None,
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-01T00:00:00Z",
            )
            session.add(paper)
            session.flush()
            version = PaperVersion(paper_id=paper.id, version=1, created_at="2026-01-01T00:00:00Z")
            session.add(version)
            session.flush()
            session.add(
                Screening(
                    paper_id=paper.id,
                    announcement_id=announcement.id,
                    search_id=None,
                    review_id=None,
                    paper_version=1,
                    rank_similarity=0.8,
                    score=80,
                    topic_score=80,
                    method_score=80,
                    grp="direct",
                    status="analysed",
                    created_at="2026-01-01T00:00:00Z",
                    updated_at="2026-01-01T00:00:00Z",
                )
            )
            session.add(
                Verdict(
                    paper_version_id=version.id,
                    claim_id=claim.id,
                    verdict=kind,
                    quote="Evidence",
                    explanation=None,
                    model="test",
                    stale_reason=None,
                    created_at="2026-01-01T00:00:00Z",
                )
            )

    signed_in.post("/claims", data={"csrf_token": csrf_from(signed_in, "/claims"), "text": "Claim without verdicts"})
    with sessions() as session:
        claim_without_verdicts = session.scalar(select(Claim).where(Claim.text == "Claim without verdicts"))
        assert claim_without_verdicts is not None

    page = signed_in.get("/claims")

    for kind in ("supports", "contradicts", "extends"):
        assert f'href="/overview/list/{kind}?claim_id={claim.id}"' in page.text
        assert f">{kind.title()}: 1</a>" in page.text
    for kind in ("Supports", "Contradicts", "Extends"):
        assert f">{kind}: 0</span>" in page.text
        assert f'href="/overview/list/{kind.lower()}?claim_id={claim_without_verdicts.id}"' not in page.text
    assert "Supports paper" in signed_in.get(f"/overview/list/supports?claim_id={claim.id}").text


def test_claim_changes_mark_affected_verdicts_stale_and_enqueue_embedding(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/claims")
    for text in ("First claim", "Second claim"):
        response = signed_in.post("/claims", data={"csrf_token": token, "text": text, "disclosure_ack": "yes"})
        assert response.status_code == 200

    with sessions.begin() as session:
        first, second = session.scalars(select(Claim).order_by(Claim.id)).all()
        paper = Paper(
            arxiv_id="2601.00001",
            latest_version=1,
            title="A paper",
            abstract="Abstract",
            authors="[]",
            categories='["astro-ph.CO"]',
            submitted_at=None,
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
        )
        session.add(paper)
        session.flush()
        version = PaperVersion(paper_id=paper.id, version=1, created_at="2026-01-01T00:00:00Z")
        session.add(version)
        session.flush()
        session.add_all(
            [
                Verdict(
                    paper_version_id=version.id,
                    claim_id=first.id,
                    verdict="supports",
                    quote="Evidence",
                    explanation=None,
                    model="test",
                    stale_reason=None,
                    created_at="2026-01-01T00:00:00Z",
                ),
                Verdict(
                    paper_version_id=version.id,
                    claim_id=second.id,
                    verdict="supports",
                    quote="Evidence",
                    explanation=None,
                    model="test",
                    stale_reason=None,
                    created_at="2026-01-01T00:00:00Z",
                ),
            ]
        )
        first_id, second_id = first.id, second.id

    page = signed_in.get("/claims")
    edit_field = search(r'<textarea id="claim-' + str(first_id) + r'" name="([^"]+)"', page.text)
    assert edit_field is not None
    edit = signed_in.post(
        f"/claims/{first_id}",
        data={"csrf_token": token, edit_field.group(1): "First claim, revised"},
    )
    delete = signed_in.post(f"/claims/{second_id}/delete", data={"csrf_token": token})

    assert edit.status_code == delete.status_code == 200
    assert "1 verdict" in edit.text
    assert "1 verdict" in delete.text
    with sessions() as session:
        claims = session.scalars(select(Claim).order_by(Claim.id)).all()
        assert claims[0].text == "First claim, revised"
        assert claims[1].deleted_at is not None
        assert [verdict.stale_reason for verdict in session.scalars(select(Verdict).order_by(Verdict.id))] == [
            "claim_changed",
            "claim_changed",
        ]
        assert [job.idempotency_key for job in session.scalars(select(Job).order_by(Job.id))] == [
            "embed_profile:1",
            "embed_profile:2",
            "embed_profile:3",
            "embed_profile:4",
        ]


def test_claim_change_without_live_verdicts_preserves_stale_reasons_and_enqueues_embedding(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/claims")
    signed_in.post("/claims", data={"csrf_token": token, "text": "Claim", "disclosure_ack": "yes"})
    signed_in.post("/claims", data={"csrf_token": token, "text": "Claim without verdicts"})
    with sessions.begin() as session:
        claims = session.scalars(select(Claim).order_by(Claim.id)).all()
        claim, claim_without_verdicts = claims
        assert claim is not None
        paper = Paper(
            arxiv_id="2601.00002",
            latest_version=1,
            title="A paper",
            abstract="Abstract",
            authors="[]",
            categories='["astro-ph.CO"]',
            submitted_at=None,
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
        )
        session.add(paper)
        session.flush()
        version = PaperVersion(paper_id=paper.id, version=1, created_at="2026-01-01T00:00:00Z")
        session.add(version)
        session.flush()
        session.add(
            Verdict(
                paper_version_id=version.id,
                claim_id=claim.id,
                verdict="supports",
                quote="Evidence",
                explanation=None,
                model="test",
                stale_reason="new_version",
                created_at="2026-01-01T00:00:00Z",
            )
        )
        claim_id = claim.id
        claim_without_verdicts_id = claim_without_verdicts.id

    edit = signed_in.post(f"/claims/{claim_id}", data={"csrf_token": token, "text": "Claim revised"})
    delete = signed_in.post(f"/claims/{claim_without_verdicts_id}/delete", data={"csrf_token": token})

    assert edit.status_code == 200
    assert "0 verdicts became out of date" in edit.text
    assert delete.status_code == 200
    assert "0 verdicts became out of date" in delete.text
    with sessions() as session:
        assert session.scalar(select(Verdict.stale_reason)) == "new_version"
        assert session.get(Setting, 1).profile_revision == 4  # type: ignore[union-attr]
        assert [job.idempotency_key for job in session.scalars(select(Job).order_by(Job.id))] == [
            "embed_profile:1",
            "embed_profile:2",
            "embed_profile:3",
            "embed_profile:4",
        ]


def test_unchanged_claim_does_not_enqueue_another_embedding(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/claims")
    signed_in.post("/claims", data={"csrf_token": token, "text": "Claim", "disclosure_ack": "yes"})
    with sessions() as session:
        claim = session.scalar(select(Claim))
        assert claim is not None
        claim_id = claim.id

    response = signed_in.post(f"/claims/{claim_id}", data={"csrf_token": token, "text": "Claim"})

    assert response.status_code == 200
    assert "0 verdicts became out of date" in response.text
    with sessions() as session:
        assert session.get(Setting, 1).profile_revision == 1  # type: ignore[union-attr]
        assert [job.idempotency_key for job in session.scalars(select(Job).order_by(Job.id))] == ["embed_profile:1"]


def test_missing_or_deleted_claims_return_not_found(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    token = csrf_from(signed_in, "/claims")
    signed_in.post("/claims", data={"csrf_token": token, "text": "Claim", "disclosure_ack": "yes"})
    with sessions() as session:
        claim = session.scalar(select(Claim))
        assert claim is not None
        claim_id = claim.id

    deleted = signed_in.post(f"/claims/{claim_id}/delete", data={"csrf_token": token})

    assert deleted.status_code == 200
    assert signed_in.post(f"/claims/{claim_id}", data={"csrf_token": token, "text": "New text"}).status_code == 404
    assert signed_in.post(f"/claims/{claim_id}/delete", data={"csrf_token": token}).status_code == 404
    assert signed_in.post("/claims/999", data={"csrf_token": token, "text": "New text"}).status_code == 404
    assert signed_in.post("/claims/999/delete", data={"csrf_token": token}).status_code == 404
