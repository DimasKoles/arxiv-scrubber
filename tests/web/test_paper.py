"""Paper detail and re-analysis pages (AC-10 through AC-12)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Claim, Job, Paper, PaperVersion, Screening, Search, Verdict

from .web_helpers import confirm_dialog, csrf_from, require_confirmation

STAMP = "2026-11-27T21:00:00Z"


def _paper() -> Paper:
    return Paper(
        arxiv_id="2611.01234",
        latest_version=2,
        title="A detailed paper",
        abstract="Abstract",
        authors='["A. Researcher", "B. Scientist"]',
        categories='["astro-ph.CO"]',
        submitted_at=STAMP,
        created_at=STAMP,
        updated_at=STAMP,
    )


def _screening(paper_id: int, *, status: str = "analysed") -> Screening:
    return Screening(
        paper_id=paper_id,
        announcement_id=None,
        search_id=1,
        paper_version=2,
        rank_similarity=0.7,
        score=92,
        reason="Directly tests your claim.",
        status=status,
        created_at=STAMP,
        updated_at=STAMP,
    )


def _seed_detail(sessions: sessionmaker[Session], *, stale_reason: str | None = None) -> tuple[int, int]:
    with sessions.begin() as session:
        paper = _paper()
        claim = Claim(
            text="The effect vanishes below T.",
            source="manual",
            source_ref=None,
            created_at=STAMP,
            updated_at=STAMP,
            deleted_at=None,
        )
        search = Search(
            period_start="2026-11-01",
            period_end="2026-11-27",
            status="ready",
            last_error=None,
            created_at=STAMP,
            finished_at=STAMP,
        )
        session.add_all((paper, claim, search))
        session.flush()
        old = PaperVersion(paper_id=paper.id, version=1, created_at=STAMP)
        latest = PaperVersion(paper_id=paper.id, version=2, created_at=STAMP)
        screening = _screening(paper.id)
        screening.search_id = search.id
        session.add_all((old, latest, screening))
        session.flush()
        session.add_all(
            (
                Verdict(
                    paper_version_id=old.id,
                    claim_id=claim.id,
                    verdict="supports",
                    quote="we find no detectable signal below T = 2.1 K",
                    explanation="The measurement supports $x_1$ <script>unsafe()</script>.",
                    model="test",
                    stale_reason=stale_reason,
                    created_at=STAMP,
                ),
                Verdict(
                    paper_version_id=latest.id,
                    claim_id=claim.id,
                    verdict="unclear",
                    quote=None,
                    explanation="The evidence is not sufficient.",
                    model="test",
                    stale_reason=None,
                    created_at=STAMP,
                ),
            )
        )
        return paper.id, latest.id


def test_paper_renders_metadata_evidence_and_downgrades_unquoted_verdict(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, _ = _seed_detail(sessions)

    response = signed_in.get(f"/papers/{paper_id}")

    assert response.status_code == 200
    assert "A detailed paper" in response.text
    assert "A. Researcher, B. Scientist" in response.text
    assert "astro-ph.CO" in response.text
    assert "score 92/100" in response.text
    assert "Directly tests your claim." in response.text
    assert "https://arxiv.org/pdf/2611.01234v2" in response.text
    assert "we find no detectable signal below T = 2.1 K" in response.text
    assert "paper version v1" in response.text
    assert "Claim 1. The effect vanishes below T." in response.text
    assert "unclear" in response.text
    assert "contradicts" not in response.text


def test_paper_uses_the_digest_score_breakdown_and_explains_zero_method_score(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, _ = _seed_detail(sessions)
    with sessions.begin() as session:
        screening = session.scalar(select(Screening))
        assert screening is not None
        screening.topic_score = 95
        screening.method_score = 0

    page = signed_in.get(f"/papers/{paper_id}").text

    assert "Topic match 95/100 · Method match 0/100" in page
    assert "0 means no close match on that dimension, not an error." in page


def test_below_threshold_paper_explains_its_relation_and_offers_analysis(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, _ = _seed_detail(sessions)
    with sessions.begin() as session:
        screening = session.scalar(select(Screening))
        assert screening is not None
        screening.grp = "none"
        screening.relation = "same_problem"
        screening.topic_score = 59
        screening.method_score = 100
        screening.status = "scored"

    page = signed_in.get(f"/papers/{paper_id}").text

    assert "Topic match is below 60" in page
    assert "Analyse now" in page


def test_paper_renders_escaped_math_explanations_for_every_verdict_kind(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, latest_version_id = _seed_detail(sessions)
    with sessions.begin() as session:
        claim = Claim(
            text="The method generalises.",
            source="manual",
            source_ref=None,
            created_at=STAMP,
            updated_at=STAMP,
            deleted_at=None,
        )
        session.add(claim)
        session.flush()
        session.add(
            Verdict(
                paper_version_id=latest_version_id,
                claim_id=claim.id,
                verdict="extends",
                quote="the method applies beyond the original setting",
                explanation="It extends the result to $y^2$.",
                model="test",
                stale_reason=None,
                created_at=STAMP,
            )
        )

    response = signed_in.get(f"/papers/{paper_id}")

    assert "The measurement supports x₁ &lt;script&gt;unsafe()&lt;/script&gt;." in response.text
    assert "The evidence is not sufficient." in response.text
    assert "It extends the result to y²." in response.text


def test_paper_keeps_a_tex_quote_verbatim_while_rendering_its_fragment_as_code(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, _ = _seed_detail(sessions)
    quote = r"We obtain \varepsilon_{\mathrm{L}}\propto\Lambda^{-(d+1)/2}."
    with sessions.begin() as session:
        verdict = session.scalar(select(Verdict).where(Verdict.quote.is_not(None)))
        assert verdict is not None
        verdict.quote = quote

    response = signed_in.get(f"/papers/{paper_id}")

    assert '<code class="tex-fragment">\\varepsilon_{\\mathrm{L}}\\propto\\Lambda^{-(d+1)/2}</code>' in response.text
    with sessions() as session:
        assert session.scalar(select(Verdict.quote).where(Verdict.quote.is_not(None))) == quote


def test_paper_uses_a_structured_header_and_reuses_screening_feedback(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, _ = _seed_detail(sessions)
    with sessions.begin() as session:
        screening = session.scalar(select(Screening))
        assert screening is not None
        screening.grp = "direct"
        screening.full_text_read = 1

    response = signed_in.get(f"/papers/{paper_id}")

    assert 'class="paper-authors"' in response.text
    assert 'class="paper-category"' in response.text
    assert 'class="paper-relevance"' in response.text
    assert "Directly related" in response.text
    assert "Why this may matter" in response.text
    assert "Full text read" in response.text
    assert "Abstract" in response.text
    assert "2026" in response.text
    assert 'action="/screenings/1/feedback"' in response.text
    assert "Is this paper relevant to you?" in response.text
    assert 'id="feedback-screening-1" role="group" aria-label="Is this paper relevant to you?"' in response.text
    assert "Verdicts on your claims" in response.text
    assert "Is this verdict correct?" in response.text
    assert 'id="feedback-verdict-1" role="group" aria-label="Is this verdict correct?"' in response.text


def test_stale_verdict_offers_reanalysis_and_enqueue_is_idempotent(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, latest_version_id = _seed_detail(sessions, stale_reason="new_version")
    page = signed_in.get(f"/papers/{paper_id}")

    assert "out of date — new paper version" in page.text
    assert "Analyse again" in page.text

    token = csrf_from(signed_in, f"/papers/{paper_id}")
    queued = signed_in.post(
        f"/papers/{paper_id}/reanalyse", data={"csrf_token": token, "confirmed": "1", "confirmed_upper": "unknown"}
    )
    duplicate = signed_in.post(
        f"/papers/{paper_id}/reanalyse", data={"csrf_token": token, "confirmed": "1", "confirmed_upper": "unknown"}
    )

    assert queued.status_code == duplicate.status_code == 200
    assert 'id="analysis-status"' in queued.text
    assert "Analysis queued" in queued.text
    assert "Analysis already queued" in duplicate.text
    with sessions() as session:
        jobs = session.scalars(select(Job).where(Job.type == "analyse_paper")).all()
        assert len(jobs) == 1
        assert jobs[0].payload == f'{{"paper_version_id":{latest_version_id},"screening_id":1}}'
        assert jobs[0].idempotency_key == f"analyse:{latest_version_id}:0"


def test_screened_only_and_failed_analysis_are_explained(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, _ = _seed_detail(sessions)
    with sessions.begin() as session:
        screening = session.scalar(select(Screening))
        assert screening is not None
        screening.status = "screened_only_budget"

    screened_only = signed_in.get(f"/papers/{paper_id}")
    assert "Screened only — budget reached" in screened_only.text
    assert "Analyse now" in screened_only.text

    with sessions.begin() as session:
        screening = session.scalar(select(Screening))
        assert screening is not None
        screening.status = "analysis_failed"

    failed = signed_in.get(f"/papers/{paper_id}")
    assert "Analysis could not be completed" in failed.text
    assert "Try again" in failed.text


def test_unknown_paper_is_not_found(signed_in: TestClient) -> None:
    assert signed_in.get("/papers/999").status_code == 404


def test_confirming_reanalysis_replaces_the_dialog_with_the_status(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    paper_id, _ = _seed_detail(sessions, stale_reason="new_version")
    require_confirmation(sessions)
    headers = {"HX-Request": "true"}

    asked = signed_in.post(
        f"/papers/{paper_id}/reanalyse",
        data={"csrf_token": csrf_from(signed_in, f"/papers/{paper_id}")},
        headers=headers,
    )
    assert 'id="spend-confirmation"' in asked.text

    confirmed = confirm_dialog(signed_in, asked.text, htmx=True)

    assert 'id="spend-confirmation"' not in confirmed.text
    assert 'id="analysis-status"' in confirmed.text and "Analysis queued" in confirmed.text
    with sessions() as session:
        assert len(session.scalars(select(Job).where(Job.type == "analyse_paper")).all()) == 1
