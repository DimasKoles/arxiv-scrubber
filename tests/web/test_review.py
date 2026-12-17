"""Initial-review pages (AC-05, AC-06, AC-08, AC-09, AC-12, AC-15, AC-17)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Claim,
    Feedback,
    Job,
    Paper,
    PaperText,
    PaperVersion,
    Review,
    RoleBinding,
    Screening,
    Setting,
    SpendEntry,
    Verdict,
)

from .web_helpers import add_working_connection, csrf_from

STAMP = "2026-01-01T00:00:00Z"


def _ready_for_review(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.provider_base_url = "https://api.example.test/v1"
        settings.provider_api_key = "sk-review-key"
        settings.model_screen = "screen"
        settings.model_analyse = "analyse"
        session.add(Claim(text="The effect is real.", source="manual", created_at=STAMP, updated_at=STAMP))
        from arxiv_scrubber.adapters.store.models import ProfileTopic

        session.add(ProfileTopic(kind="topic", text="cosmology", created_at=STAMP, updated_at=STAMP))


def _paper(session: Session, number: int, title: str) -> Paper:
    paper = Paper(
        arxiv_id=f"2601.{number:05d}",
        latest_version=1,
        title=title,
        abstract="Abstract",
        authors="[]",
        categories='["astro-ph.CO"]',
        submitted_at=STAMP,
        created_at=STAMP,
        updated_at=STAMP,
    )
    session.add(paper)
    session.flush()
    return paper


def _review_fixture(sessions: sessionmaker[Session]) -> int:
    with sessions.begin() as session:
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-31",
            status="done",
            estimate_papers=3,
            estimate_low_micros=1_000_000,
            estimate_high_micros=2_000_000,
            limit_micros=3_000_000,
            profile_fingerprint="profile",
            last_error=None,
            created_at=STAMP,
            started_at=STAMP,
            finished_at=STAMP,
        )
        session.add(review)
        session.flush()
        direct, other, hidden = (
            _paper(session, 1, "Direct paper"),
            _paper(session, 2, "Other paper"),
            _paper(session, 3, "Hidden paper"),
        )
        session.add_all(
            (
                Screening(
                    paper_id=direct.id,
                    review_id=review.id,
                    paper_version=1,
                    rank_similarity=0.8,
                    score=95,
                    topic_score=95,
                    method_score=60,
                    relation="same_problem",
                    grp="direct",
                    reason="Directly studies the topic.",
                    full_text_read=1,
                    status="analysed",
                    created_at=STAMP,
                    updated_at=STAMP,
                ),
                Screening(
                    paper_id=other.id,
                    review_id=review.id,
                    paper_version=1,
                    rank_similarity=0.7,
                    score=80,
                    topic_score=35,
                    method_score=80,
                    relation="studies_method",
                    grp="other",
                    reason="Tests the method.",
                    full_text_read=0,
                    status="scored",
                    created_at=STAMP,
                    updated_at=STAMP,
                ),
                Screening(
                    paper_id=hidden.id,
                    review_id=review.id,
                    paper_version=1,
                    rank_similarity=0.1,
                    score=10,
                    topic_score=10,
                    method_score=5,
                    relation="unrelated",
                    grp="none",
                    reason="Outside the profile.",
                    full_text_read=0,
                    status="scored",
                    created_at=STAMP,
                    updated_at=STAMP,
                ),
            )
        )
        claim = Claim(text="The effect is real.", source="manual", created_at=STAMP, updated_at=STAMP)
        session.add(claim)
        session.flush()
        version = PaperVersion(paper_id=direct.id, version=1, created_at=STAMP)
        session.add(version)
        session.flush()
        quote = "The effect is real in this experiment"
        session.add(PaperText(paper_version_id=version.id, source="html", text=f"{quote}.", fetched_at=STAMP))
        session.add(
            Verdict(
                paper_version_id=version.id,
                claim_id=claim.id,
                verdict="supports",
                quote=quote,
                explanation="The measurement directly tests the claim. Its result agrees with the claim.",
                model="analyse",
                stale_reason=None,
                created_at=STAMP,
            )
        )
        return review.id


def _start_form(client: TestClient, **values: str) -> dict[str, str]:
    return {
        "csrf_token": csrf_from(client, "/review/start"),
        "period_start": "2026-01-01",
        "period_end": "2026-01-31",
    } | values


def test_start_estimate_and_confirmation_require_a_valid_period_and_limit(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _ready_for_review(sessions)

    form = signed_in.get("/review/start")
    invalid = signed_in.post("/review/start", data=_start_form(signed_in, period_end="2025-12-31"))
    started = signed_in.post("/review/start", data=_start_form(signed_in))

    assert form.status_code == 200
    assert "Initial review" in form.text
    assert invalid.status_code == 422
    assert "cannot be earlier" in invalid.text
    assert started.status_code == 303
    with sessions.begin() as session:
        review = session.scalar(select(Review))
        assert review is not None
        review.status = "awaiting_confirmation"
        review.estimate_papers = 12
        review.estimate_low_micros = 1_000_000
        review.estimate_high_micros = 2_000_000
        review_id = review.id

    estimate = signed_in.get(f"/review/{review_id}")
    missing_limit = signed_in.post(
        f"/review/{review_id}/confirm", data={"csrf_token": csrf_from(signed_in, f"/review/{review_id}"), "limit": ""}
    )
    confirmed = signed_in.post(
        f"/review/{review_id}/confirm",
        data={"csrf_token": csrf_from(signed_in, f"/review/{review_id}"), "limit": "3.00"},
    )

    assert "12 papers" in estimate.text
    assert "1.00–2.00 USD" in estimate.text
    assert missing_limit.status_code == 422
    assert "one-off review limit is required" in missing_limit.text
    assert confirmed.status_code == 303
    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None and review.status == "running" and review.limit_micros == 3_000_000
        assert session.scalar(select(Job).where(Job.type == "review_run")) is not None


def test_estimate_form_has_an_indeterminate_progress_line_and_disables_submission(signed_in: TestClient) -> None:
    page = signed_in.get("/review/start")

    assert "data-submit-progress" in page.text
    assert 'onsubmit="this.querySelector' in page.text
    assert "disabled = true" in page.text
    assert '<progress aria-label="Calculating the paper count and cost estimate."></progress>' in page.text
    assert "%" not in page.text[page.text.index("data-submit-progress") : page.text.index("data-submit-progress") + 500]


def test_running_review_renders_advancing_known_total_progress(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "running"
        review.estimate_papers = 25
        for number in range(4, 26):
            paper = _paper(session, number, f"Progress paper {number}")
            session.add(
                Screening(
                    paper_id=paper.id,
                    review_id=review_id,
                    paper_version=1,
                    rank_similarity=0.5,
                    status="ranked" if number <= 15 else "scored",
                    created_at=STAMP,
                    updated_at=STAMP,
                )
            )

    running = signed_in.get(f"/review/{review_id}/status").text

    assert "Stage 2 of 3: judging papers — 13 of 25" in running
    assert '<progress value="41" max="100"' in running
    assert "41%" in running

    with sessions.begin() as session:
        rows = session.scalars(
            select(Screening).where(Screening.review_id == review_id, Screening.status == "ranked")
        ).all()
        for row in rows:
            row.status = "scored"
        candidates = session.scalars(
            select(Screening)
            .join(Paper)
            .where(Screening.review_id == review_id, Paper.arxiv_id >= "2601.00016", Screening.status == "scored")
        ).all()
        for row in candidates:
            row.grp = "direct"
        existing_other = session.scalar(
            select(Screening).join(Paper).where(Screening.review_id == review_id, Paper.arxiv_id == "2601.00002")
        )
        assert existing_other is not None
        existing_other.grp = "none"

    analysing = signed_in.get(f"/review/{review_id}/status").text

    assert "Stage 3 of 3: deep analysis of selected papers — 1 of 11" in analysing
    assert '<progress value="72" max="100"' in analysing
    assert "72%" in analysing

    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "done"

    finished = signed_in.get(f"/review/{review_id}/status").text

    assert "Review complete: 25 judged, 1 deeply analysed" in finished
    assert '<progress value="100" max="100"' in finished
    assert "100%" in finished


def test_running_review_with_no_analysable_papers_holds_the_bar_at_the_analysis_start(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "running"
        for row in session.scalars(select(Screening).where(Screening.review_id == review_id)):
            row.grp = "none"
            row.status = "scored"

    poll = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"}).text

    assert "Stage 3 of 3: deep analysis of selected papers" in poll
    assert '<progress value="70" max="100"' in poll


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/review/start"),
        ("post", "/review/start"),
        ("get", "/review/999"),
        ("get", "/review/999/status"),
        ("post", "/review/999/confirm"),
        ("post", "/review/999/rerun"),
    ],
)
def test_visitor_only_reaches_signin_for_every_review_route(account: TestClient, method: str, path: str) -> None:
    response = getattr(account, method)(path)

    assert response.status_code == 303
    assert response.headers["location"].startswith("/signin")


def test_review_renders_highlights_groups_hidden_entries_and_saves_feedback(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)

    page = signed_in.get(f"/review/{review_id}")

    assert page.status_code == 200
    assert page.text.index("Highlights") < page.text.index("Directly related") < page.text.index("Related otherwise")
    assert "confirms" in page.text
    assert "The effect is real" in page.text
    assert 'href="/papers/1">Direct paper</a>' in page.text
    assert 'href="https://arxiv.org/abs/2601.00001"' in page.text
    assert "Full text read" in page.text
    assert "Not relevant (1)" in page.text
    assert "Hidden paper" in page.text
    with sessions() as session:
        screening = session.scalar(select(Screening).where(Screening.review_id == review_id, Screening.grp == "direct"))
        verdict = session.scalar(select(Verdict))
        assert screening is not None
        assert verdict is not None
        screening_id = screening.id
        verdict_id = verdict.id
    marked = signed_in.post(
        f"/screenings/{screening_id}/feedback",
        data={"csrf_token": csrf_from(signed_in, f"/review/{review_id}"), "mark": "relevant"},
        headers={"HX-Request": "true"},
    )
    assert marked.status_code == 200
    agreed = signed_in.post(
        f"/verdicts/{verdict_id}/feedback",
        data={"csrf_token": csrf_from(signed_in, f"/review/{review_id}"), "mark": "agree"},
        headers={"HX-Request": "true"},
    )
    assert agreed.status_code == 200
    with sessions() as session:
        assert session.scalar(select(Feedback).where(Feedback.screening_id == screening_id)) is not None
        assert session.scalar(select(Feedback).where(Feedback.verdict_id == verdict_id)) is not None


def test_review_highlight_marks_an_undelimited_tex_quote_as_code(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        verdict = session.scalar(select(Verdict))
        paper_text = session.scalar(select(PaperText))
        assert verdict is not None
        assert paper_text is not None
        verdict.quote = paper_text.text = r"The threshold is p_{\text{th}} = 0.962(3)%."

    page = signed_in.get(f"/review/{review_id}")

    assert '<code class="tex-fragment">p_{\\text{th}} = 0.962(3)%</code>' in page.text


def test_review_leaves_the_score_scale_off_unjudged_entries(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        screening = session.scalar(select(Screening).where(Screening.review_id == review_id, Screening.grp == "other"))
        assert screening is not None
        screening.topic_score = None
        screening.method_score = None

    page = signed_in.get(f"/review/{review_id}")

    assert "Topic score: not judged · Method score: not judged" in page.text
    assert "not judged/100" not in page.text


@pytest.mark.parametrize(
    ("period_start", "period_end", "message"),
    [
        ("2026-01-01", "2025-12-31", "cannot be earlier"),
        ("2026-01-01", "2100-01-01", "cannot be in the future"),
        ("2025-01-01", "2026-11-01", "limited to 12 months"),
    ],
)
def test_start_rejects_each_invalid_period(
    signed_in: TestClient, sessions: sessionmaker[Session], period_start: str, period_end: str, message: str
) -> None:
    _ready_for_review(sessions)
    response = signed_in.post(
        "/review/start", data=_start_form(signed_in, period_start=period_start, period_end=period_end)
    )

    assert response.status_code == 422
    assert message in response.text
    with sessions() as session:
        assert session.scalars(select(Review)).all() == []


@pytest.mark.parametrize(
    ("limit", "message"),
    [("", "required"), ("0", "at least 0.01"), ("-1", "at least 0.01"), ("abc", "amount in USD")],
)
def test_confirmation_rejects_missing_or_non_positive_limits(
    signed_in: TestClient, sessions: sessionmaker[Session], limit: str, message: str
) -> None:
    _ready_for_review(sessions)
    with sessions.begin() as session:
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-31",
            status="awaiting_confirmation",
            estimate_papers=1,
            estimate_low_micros=1,
            estimate_high_micros=2,
            limit_micros=None,
            profile_fingerprint=None,
            last_error=None,
            created_at=STAMP,
            started_at=None,
            finished_at=None,
        )
        session.add(review)
        session.flush()
        review_id = review.id

    response = signed_in.post(
        f"/review/{review_id}/confirm",
        data={"csrf_token": csrf_from(signed_in, f"/review/{review_id}"), "limit": limit},
    )

    assert response.status_code == 422
    assert message in response.text
    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None and review.status == "awaiting_confirmation"


def test_zero_paper_estimate_explains_the_empty_period_without_a_confirm_action(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-01",
            status="awaiting_confirmation",
            estimate_papers=0,
            estimate_low_micros=0,
            estimate_high_micros=0,
            limit_micros=None,
            profile_fingerprint=None,
            last_error=None,
            created_at=STAMP,
            started_at=None,
            finished_at=None,
        )
        session.add(review)
        session.flush()
        review_id = review.id

    page = signed_in.get(f"/review/{review_id}")

    assert "There are no new papers in your subscribed categories for these dates." in page.text
    assert "Confirm and start review" not in page.text
    assert 'href="/review/start"' in page.text


def test_confirmation_shows_the_minimum_limit_hint(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-01",
            status="awaiting_confirmation",
            estimate_papers=1,
            estimate_low_micros=0,
            estimate_high_micros=0,
            limit_micros=None,
            profile_fingerprint=None,
            last_error=None,
            created_at=STAMP,
            started_at=None,
            finished_at=None,
        )
        session.add(review)
        session.flush()
        review_id = review.id
    page = signed_in.get(f"/review/{review_id}")
    assert "Minimum: 0.01 USD." in page.text


def test_start_explains_missing_onboarding_requirements(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.model_screen = settings.model_analyse = None
    no_models = signed_in.post("/review/start", data=_start_form(signed_in))
    assert no_models.status_code == 422
    assert 'id="model-notice"' in no_models.text
    assert "paper judging" in no_models.text and 'href="/connections"' in no_models.text
    assert "judging model role" not in no_models.text

    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.provider_base_url = "https://api.example.test/v1"
        settings.provider_api_key = "sk-review-key"
        settings.model_screen = "screen"
        settings.model_analyse = "analyse"
    no_interest = signed_in.post("/review/start", data=_start_form(signed_in))
    assert no_interest.status_code == 422
    assert "topic or method" in no_interest.text

    _ready_for_review(sessions)
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.provider_api_key = None
    no_key = signed_in.post("/review/start", data=_start_form(signed_in))

    assert no_key.status_code == 422
    assert "Connect a model on the Connections page" in no_key.text


def test_review_ended_at_a_provider_limit_shows_the_reason(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status, review.last_error = "limit_reached", "analysis model sign-in expired"

    page = signed_in.get(f"/review/{review_id}/status").text

    assert "Review limit reached" in page and "analysis model sign-in expired" in page


def test_failed_review_shows_a_localized_failure_with_its_recorded_cause_and_retry(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "failed"
        review.last_error = "review.stopped"
        review.error_detail = "HTTPStatusError (503)"

    page = signed_in.get(f"/review/{review_id}").text

    assert "The review stopped because of an error." in page
    assert "HTTPStatusError (503)" in page
    assert f'action="/review/{review_id}/rerun"' in page


@pytest.mark.parametrize(
    ("stored", "shown"),
    [
        ("The review stopped because of an error.", "The review stopped because of an error."),
        ("Waiting for arXiv.", "Waiting for arXiv."),
    ],
)
def test_failed_review_rows_written_before_the_message_keys_still_show_the_localized_text(
    signed_in: TestClient, sessions: sessionmaker[Session], stored: str, shown: str
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status, review.last_error = "failed", stored

    assert shown in signed_in.get(f"/review/{review_id}", headers={"Accept-Language": "en"}).text


def test_retry_of_a_failed_review_starts_a_new_estimate(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _ready_for_review(sessions)
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "failed"

    retried = signed_in.post(
        f"/review/{review_id}/rerun",
        data={"csrf_token": csrf_from(signed_in, f"/review/{review_id}")},
        follow_redirects=False,
    )

    assert (retried.status_code, retried.text) == (303, "")
    with sessions() as session:
        created = session.scalars(select(Review).where(Review.id != review_id)).all()
    assert [(item.status, item.period_start, item.period_end) for item in created] == [
        ("estimating", "2026-01-01", "2026-01-31")
    ]
    assert retried.headers["location"] == f"/review/{created[0].id}"


def test_start_page_lists_previous_reviews_with_period_status_papers_and_spend(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        session.add(
            SpendEntry(
                day="2026-01-01",
                stage="judge",
                job_id=None,
                review_id=review_id,
                model="m",
                reserved_micros=0,
                actual_micros=230000,
                status="settled",
                created_at=STAMP,
                settled_at=STAMP,
            )
        )

    page = signed_in.get("/review/start").text

    assert "Previous reviews" in page
    assert "1–31 January 2026" in page
    assert "Done" in page and "3 papers" in page and "0.23 USD" in page


def test_running_review_shows_that_its_last_attempt_is_retrying(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "running"
        session.add(
            Job(
                type="review_run",
                payload=f'{{"review_id":{review_id},"categories":[],"step":0}}',
                idempotency_key="retrying-review",
                status="queued",
                attempts=2,
                max_attempts=5,
                next_run_at="2026-01-01T00:04:00Z",
                locked_at=None,
                last_error="ArxivUnavailable",
                paused_reason=None,
                created_at=STAMP,
                finished_at=None,
            )
        )

    text = signed_in.get(f"/review/{review_id}/status").text

    assert "Last attempt failed" in text
    assert "arXiv unavailable" in text
    assert "2/5" in text
    assert "2026-01-01 00:04 UTC" in text


def test_review_status_refreshes_results_when_a_running_review_finishes(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    review_id = _review_fixture(sessions)
    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "running"
        for screening in session.scalars(select(Screening).where(Screening.review_id == review_id)):
            session.delete(screening)

    running_page = signed_in.get(f"/review/{review_id}")

    assert "Papers are still being assigned…" in running_page.text
    assert "No directly related papers yet" not in running_page.text
    assert "No related papers otherwise" not in running_page.text

    with sessions.begin() as session:
        review = session.get(Review, review_id)
        assert review is not None
        review.status = "done"
        paper = _paper(session, 4, "Placed after polling")
        session.add(
            Screening(
                paper_id=paper.id,
                review_id=review_id,
                paper_version=1,
                rank_similarity=0.9,
                score=90,
                topic_score=90,
                method_score=70,
                relation="same_problem",
                grp="direct",
                reason="Placed after polling.",
                full_text_read=0,
                status="scored",
                created_at=STAMP,
                updated_at=STAMP,
            )
        )

    poll = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"})

    assert poll.headers["HX-Refresh"] == "true"

    finished_page = signed_in.get(f"/review/{review_id}")
    assert "Placed after polling" in finished_page.text


def test_estimate_page_shows_calls_for_a_connection_without_a_per_call_price(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="openai",
                label="My subscription",
                base_url=None,
                api_key="key",
                cost_class="subscription",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        session.flush()
        session.add(RoleBinding(role="judging", connection_id=1, model="m", evaluated=1))
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-31",
            status="awaiting_confirmation",
            estimate_papers=80,
            estimate_low_micros=0,
            estimate_high_micros=0,
            created_at="2026-01-01T00:00:00Z",
        )
        session.add(review)
        session.flush()
        review_id = review.id

    page = signed_in.get(f"/review/{review_id}")
    fragment = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"})

    for text in (page.text, fragment.text):
        assert "About 10 calls for Paper judging through My subscription" in text
        assert "Estimated cost" not in text


def test_free_only_estimate_hides_cost_and_confirms_with_the_safety_cap(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="openrouter_free",
                label="My free key",
                base_url=None,
                api_key="key",
                cost_class="free",
                status="working",
                last_error=None,
                tested_at=None,
                created_at=STAMP,
            )
        )
        session.flush()
        session.add(RoleBinding(role="judging", connection_id=1, model="m", evaluated=1))
        session.add(RoleBinding(role="judging_analysis", connection_id=1, model="m", evaluated=1))
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-31",
            status="awaiting_confirmation",
            estimate_papers=80,
            estimate_low_micros=0,
            estimate_high_micros=0,
            created_at=STAMP,
        )
        session.add(review)
        session.flush()
        review_id = review.id

    page = signed_in.get(f"/review/{review_id}")
    summary = page.text.split("<main", 1)[1].split("<details")[0]
    confirmed = signed_in.post(
        f"/review/{review_id}/confirm", data={"csrf_token": csrf_from(signed_in, f"/review/{review_id}")}
    )

    assert "Free key: no money is charged" in summary
    assert "About 10 calls for Paper judging through My free key" in summary
    assert "$" not in summary
    assert "<details>" in page.text and "Safety limit: 0.19 USD" in page.text
    assert 'name="limit"' in page.text and 'value="0.19"' in page.text and " required" not in page.text
    # 80 papers: 10 judge calls at 400 micros per paper, 4 analyses at 10 000; ceil(1.3 * 72 000) doubled is 0.19
    assert confirmed.status_code == 303
    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None and review.status == "running" and review.limit_micros == 190_000


def test_start_page_blocks_the_form_before_submit_while_a_model_is_not_connected(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    blocked = signed_in.get("/review/start").text

    assert 'id="model-notice"' in blocked
    assert "No model is connected for: paper judging" in blocked
    assert '<a class="button" href="/connections">Connect a model</a>' in blocked
    assert '<button type="submit" disabled aria-describedby="model-notice">Estimate review</button>' in blocked

    add_working_connection(sessions)
    ready = signed_in.get("/review/start").text
    assert "model-notice" not in ready
    assert '<button type="submit">Estimate review</button>' in ready
