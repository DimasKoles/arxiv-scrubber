"""Provenance block on the paper page (AC-09, AC-10): recorded, history, not recorded and judged only."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    AnalysisRun,
    CallPaper,
    Claim,
    Judgement,
    Paper,
    PaperVersion,
    SpendEntry,
    Verdict,
)

STAMP = "2026-12-01T10:00:00Z"
UTC_TEXT = "UTC"


def _paper(session: Session, arxiv_id: str) -> int:
    paper = Paper(
        arxiv_id=arxiv_id,
        latest_version=2,
        title=f"Paper {arxiv_id}",
        abstract="Abstract",
        authors='["A. Researcher"]',
        categories='["astro-ph.CO"]',
        submitted_at=STAMP,
        created_at=STAMP,
        updated_at=STAMP,
    )
    session.add(paper)
    session.flush()
    return paper.id


def _version(session: Session, paper_id: int, version: int) -> int:
    row = PaperVersion(paper_id=paper_id, version=version, created_at=STAMP)
    session.add(row)
    session.flush()
    return row.id


def _judgement(session: Session, version_id: int, *, model: str | None, full_text: bool = False) -> None:
    session.add(
        Judgement(
            paper_version_id=version_id,
            profile_fingerprint="profile",
            topic_score=70,
            method_score=60,
            relation="same_problem",
            reason="Close to the claim.",
            matched_method=None,
            full_text_read=int(full_text),
            model=model,
            connection_id=None,
            connection_label="OpenRouter" if model else None,
            action_id=None,
            created_at="2026-12-17T05:33:00Z",
        )
    )


def _run(session: Session, version_id: int, *, model: str, at: str, source: str = "html") -> None:
    session.add(
        AnalysisRun(
            paper_version_id=version_id,
            action_id=None,
            model=model,
            connection_id=None,
            connection_label="OpenRouter",
            text_source=source,
            created_at=at,
        )
    )


def _verdict(session: Session, version_id: int, *, model: str, at: str) -> None:
    claim = session.get(Claim, 1) or Claim(
        text="The effect vanishes below T.", source="manual", source_ref=None, created_at=STAMP, updated_at=STAMP
    )
    session.add(claim)
    session.flush()
    session.add(
        Verdict(
            paper_version_id=version_id,
            claim_id=claim.id,
            verdict="extends",
            quote="we find no signal",
            explanation="Extends the claim.",
            model=model,
            stale_reason=None,
            created_at=at,
        )
    )


def _call(session: Session, *versions: int, stage: str, micros: int, at: str, cost_class: str = "priced") -> None:
    entry = SpendEntry(
        day=at[:10],
        stage=stage,
        connection_label="OpenRouter",
        model="model-x",
        cost_class=cost_class,
        cost_source="reported",
        reserved_micros=micros,
        actual_micros=micros if cost_class == "priced" else 0,
        outcome="ok",
        status="settled",
        created_at=at,
        settled_at=at,
    )
    session.add(entry)
    session.flush()
    session.add_all(CallPaper(spend_entry_id=entry.id, paper_version_id=version) for version in versions)


def _page(client: TestClient, paper_id: int) -> str:
    response = client.get(f"/papers/{paper_id}")
    assert response.status_code == 200
    return response.text


def test_judged_and_analysed_paper_shows_models_text_version_cost_share_and_journal_link(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        paper_id = _paper(session, "2612.00001")
        other = _version(session, _paper(session, "2612.00002"), 1)
        version = _version(session, paper_id, 2)
        _judgement(session, version, model="model-j")
        _run(session, version, model="model-y", at="2026-12-17T09:10:00Z")
        _verdict(session, version, model="model-y", at="2026-12-17T09:12:00Z")
        _call(session, version, other, stage="judge", micros=800, at="2026-12-17T05:33:00Z")
        _call(session, version, other, stage="judge", micros=800, at="2026-12-17T05:34:00Z")
        _call(session, version, stage="analyse", micros=30000, at="2026-12-17T09:11:00Z")
        _call(session, version, stage="answer", micros=999000, at="2026-12-17T09:30:00Z")

    page = _page(signed_in, paper_id)

    assert "Where these results come from" in page
    assert "2026-12-17 05:33 UTC · model-j via OpenRouter · abstract" in page
    assert "2026-12-17 09:10 UTC · model-y via OpenRouter · full text (html) · version v2" in page
    assert "0.03 USD (incl. 0.0008 USD share of 2 batches)" in page
    assert "made by model-y on 2026-12-17 09:12 UTC" in page
    assert f'href="/journal?paper={paper_id}"' in page
    assert "Earlier" not in page


def test_reanalysis_keeps_the_earlier_run_as_a_history_line_and_costs_both(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        paper_id = _paper(session, "2612.00003")
        old = _version(session, paper_id, 1)
        new = _version(session, paper_id, 2)
        _judgement(session, new, model="model-j", full_text=True)
        _run(session, old, model="model-z", at="2026-12-12T08:00:00Z", source="pdf")
        _run(session, new, model="model-y", at="2026-12-17T09:10:00Z")
        _verdict(session, new, model="model-y", at="2026-12-17T09:12:00Z")
        _call(session, old, stage="analyse", micros=280000, at="2026-12-12T08:01:00Z")
        _call(session, new, stage="analyse", micros=30000, at="2026-12-17T09:11:00Z")

    page = _page(signed_in, paper_id)

    assert "2026-12-12 08:00 UTC · model-z via OpenRouter · v1 · 0.28 USD" in page
    assert "model-y via OpenRouter · full text (html) · version v2" in page
    assert "model-j via OpenRouter · full text<" in page
    assert "0.31 USD" in page


def test_paper_processed_before_the_feature_shows_not_recorded_instead_of_a_guess(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        paper_id = _paper(session, "2612.00004")
        version = _version(session, paper_id, 2)
        _judgement(session, version, model=None)
        _verdict(session, version, model="legacy-model", at="2026-11-01T09:12:00Z")

    page = _page(signed_in, paper_id)

    assert page.count("not recorded") >= 3
    assert "not analysed" not in page
    assert "made by legacy-model on 2026-11-01 09:12 UTC" in page
    assert " USD" not in page


def test_judged_only_paper_says_not_analysed(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        paper_id = _paper(session, "2612.00005")
        version = _version(session, paper_id, 2)
        _judgement(session, version, model="model-j")
        _call(session, version, stage="judge", micros=0, at="2026-12-17T05:33:00Z", cost_class="free")

    page = _page(signed_in, paper_id)

    assert "model-j via OpenRouter" in page
    assert "not analysed" in page
    assert "1 call on quota" in page
