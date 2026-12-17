"""Digest pages (AC-08, AC-09, AC-14)."""

from __future__ import annotations

import json
from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    Announcement,
    AnnouncementPaper,
    Claim,
    Feedback,
    Job,
    Paper,
    PaperVersion,
    Screening,
    Verdict,
)

from .test_category_picker import compiled_catalogs  # noqa: F401 - fixture
from .web_helpers import csrf_from

STAMP = "2026-11-27T21:00:00Z"


def _announcement(day: str, category: str = "astro-ph.CO", status: str = "ready") -> Announcement:
    return Announcement(
        announce_date=day,
        category=category,
        status=status,
        attempts=0,
        last_error=None,
        published_at=STAMP,
        ready_at=STAMP if status == "ready" else None,
        created_at=STAMP,
    )


def _paper(number: int) -> Paper:
    return Paper(
        arxiv_id=f"2611.{number:05d}",
        latest_version=1,
        title=f"Paper {number}",
        abstract="Abstract",
        authors='["A. Researcher"]',
        categories='["astro-ph.CO"]',
        submitted_at=STAMP,
        created_at=STAMP,
        updated_at=STAMP,
    )


def _screening(paper_id: int, announcement_id: int, *, score: int | None, similarity: float, status: str) -> Screening:
    return Screening(
        paper_id=paper_id,
        announcement_id=announcement_id,
        search_id=None,
        paper_version=1,
        rank_similarity=similarity,
        score=score,
        reason="Matches your research.",
        status=status,
        created_at=STAMP,
        updated_at=STAMP,
    )


def test_digest_orders_scored_entries_before_mapped_rankings_and_deduplicates_papers(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        first = _announcement("2026-11-27")
        second = _announcement("2026-11-27", "cs.AI")
        high, low = _paper(1), _paper(2)
        session.add_all((first, second, high, low))
        session.flush()
        session.add_all(
            (
                _screening(high.id, first.id, score=88, similarity=0.7, status="scored"),
                _screening(high.id, second.id, score=100, similarity=0.7, status="scored"),
                _screening(low.id, first.id, score=None, similarity=0.8, status="ranked"),
            )
        )

    response = signed_in.get("/digest/2026-11-27?show_below=1")

    assert response.status_code == 200
    assert response.text.count("Paper 1") == 1
    assert response.text.index("Paper 1") < response.text.index("Paper 2")
    assert "100" in response.text
    assert "100" in response.text
    assert "Matches your research." in response.text
    assert "https://arxiv.org/abs/2611.00001" in response.text


def test_digest_prompts_for_feedback_until_top_ten_precision_has_a_mark(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    today = date.today().isoformat()
    with sessions.begin() as session:
        announcement = _announcement(today)
        paper = _paper(1)
        session.add_all((announcement, paper))
        session.flush()
        screening = _screening(paper.id, announcement.id, score=88, similarity=0.7, status="scored")
        session.add(screening)
        session.flush()
        screening_id = screening.id

    before_mark = signed_in.get(f"/digest/{today}")

    assert "Mark a few papers to make this digest more accurate" in before_mark.text
    assert before_mark.text.index("Mark a few papers") < before_mark.text.index("Paper 1")

    with sessions.begin() as session:
        screening = session.get(Screening, screening_id)
        assert screening is not None
        session.add(
            Feedback(
                screening_id=screening.id,
                verdict_id=None,
                paper_id=screening.paper_id,
                mark="relevant",
                created_at=STAMP,
            )
        )

    after_mark = signed_in.get(f"/digest/{today}")

    assert "Mark a few papers to make this digest more accurate" not in after_mark.text


def test_digest_returns_not_found_for_an_invalid_announcement_day(signed_in: TestClient) -> None:
    response = signed_in.get("/digest/not-a-date")

    assert response.status_code == 404


def test_digest_shows_processing_and_unavailable_and_no_announcement_states(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add_all(
            (
                _announcement("2026-11-25", status="processing"),
                _announcement("2026-11-26", status="unavailable"),
                _announcement("2026-11-27", status="no_announcement"),
            )
        )

    processing = signed_in.get("/digest/2026-11-25")
    unavailable = signed_in.get("/digest/2026-11-26")
    no_announcement = signed_in.get("/digest/2026-11-27")
    absent_day = signed_in.get("/digest/2026-11-28")

    assert "Announcement for" in processing.text
    assert 'id="digest-status"' in processing.text
    assert "arXiv unavailable, will retry" in unavailable.text
    assert "No announcement today" in no_announcement.text
    assert "No announcement today" in absent_day.text


def test_digest_keeps_ready_categories_visible_while_another_category_is_processing(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        ready = _announcement("2026-11-25", "quant-ph")
        processing = _announcement("2026-11-25", "astro-ph.CO", "processing")
        ready_paper, processing_paper = _paper(1), _paper(2)
        session.add_all((ready, processing, ready_paper, processing_paper))
        session.flush()
        session.add_all(
            (
                AnnouncementPaper(announcement_id=ready.id, paper_id=ready_paper.id, kind="new"),
                AnnouncementPaper(announcement_id=processing.id, paper_id=processing_paper.id, kind="new"),
                _screening(ready_paper.id, ready.id, score=88, similarity=0.7, status="scored"),
            )
        )

    response = signed_in.get("/digest/2026-11-25")

    assert "Paper 1" in response.text
    assert "astro-ph.CO: 0 of 1 paper judged" in response.text
    assert 'id="digest-status"' in response.text


@pytest.mark.usefixtures("compiled_catalogs")
def test_digest_uses_localized_date_navigation_and_explains_an_empty_digest(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add_all((_announcement("2026-12-10"), _announcement("2026-12-11"), _announcement("2026-12-12")))

    response = signed_in.get("/digest/2026-12-11", headers={"accept-language": "ru"})

    assert "пятница, 11 декабря 2026" in response.text
    assert "← 10 декабря" in response.text and "12 декабря →" in response.text
    assert "Сегодня" in response.text
    assert "Отобранные статьи и их релевантность появятся здесь после обработки объявления." in response.text


def test_digest_explains_a_paused_day_and_links_to_status(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-25", status="processing")
        session.add(announcement)
        session.flush()
        session.add(
            Job(
                type="screen",
                payload=json.dumps({"announcement_id": announcement.id}),
                status="queued",
                attempts=0,
                max_attempts=5,
                next_run_at="2026-11-26T07:30:00Z",
                paused_reason="limit_reached",
                created_at=STAMP,
            )
        )

    response = signed_in.get("/digest/2026-11-25")

    assert "Paused: the model limit was reached; continues:" in response.text
    assert "Announcement for" not in response.text
    assert 'href="/status"' in response.text


def test_digest_with_no_model_connection_links_to_connections_without_a_resume_promise(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-25", status="processing")
        session.add(announcement)
        session.flush()
        session.add(
            Job(
                type="screen",
                payload=json.dumps({"announcement_id": announcement.id}),
                status="queued",
                attempts=0,
                max_attempts=5,
                next_run_at="2026-11-26T07:30:00Z",
                paused_reason="model_unavailable",
                created_at=STAMP,
            )
        )

    response = signed_in.get("/digest/2026-11-25")

    assert 'href="/connections"' in response.text
    assert "model for evaluating papers is not connected" in response.text
    assert "continues:" not in response.text


def test_digest_marks_days_restored_from_the_export_api(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        announcement.source = "backfill"
        session.add(announcement)

    response = signed_in.get("/digest/2026-11-27?show_below=1")

    assert "This day was restored from arXiv search" in response.text


def test_digest_marks_both_budget_limited_states(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        first, second = _paper(1), _paper(2)
        session.add_all((announcement, first, second))
        session.flush()
        session.add_all(
            (
                _screening(first.id, announcement.id, score=None, similarity=0.7, status="ranked_only_budget"),
                _screening(second.id, announcement.id, score=81, similarity=0.7, status="screened_only_budget"),
            )
        )

    response = signed_in.get("/digest/2026-11-27?show_below=1")

    assert "Budget reached" in response.text
    assert "ranked only — budget reached" in response.text
    assert "screened only — budget reached" in response.text


def test_digest_links_non_unrelated_verdict_badges_to_the_paper(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    claim_text = "A" * 100
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        supported, unrelated = _paper(1), _paper(2)
        claim = Claim(
            text=claim_text,
            source="manual",
            source_ref=None,
            created_at=STAMP,
            updated_at=STAMP,
            deleted_at=None,
        )
        session.add_all((announcement, supported, unrelated, claim))
        session.flush()
        supported_version = PaperVersion(paper_id=supported.id, version=1, created_at=STAMP)
        unrelated_version = PaperVersion(paper_id=unrelated.id, version=1, created_at=STAMP)
        session.add_all((supported_version, unrelated_version))
        session.flush()
        session.add_all(
            (
                _screening(supported.id, announcement.id, score=90, similarity=0.7, status="analysed"),
                _screening(unrelated.id, announcement.id, score=80, similarity=0.6, status="analysed"),
                Verdict(
                    paper_version_id=supported_version.id,
                    claim_id=claim.id,
                    verdict="supports",
                    quote="the result holds in the experiment",
                    explanation="Evidence confirms the result.",
                    model="test",
                    stale_reason=None,
                    created_at=STAMP,
                ),
                Verdict(
                    paper_version_id=unrelated_version.id,
                    claim_id=claim.id,
                    verdict="unrelated",
                    quote=None,
                    explanation="The topic differs.",
                    model="test",
                    stale_reason=None,
                    created_at=STAMP,
                ),
            )
        )

    response = signed_in.get("/digest/2026-11-27")

    assert f'href="/papers/{supported.id}#verdict-1"' in response.text
    assert f"Claim 1: {'A' * 77}..." in response.text
    assert f'title="{claim_text}"' in response.text
    assert f'href="/papers/{unrelated.id}#verdict-2"' not in response.text


def test_digest_deduplicates_verdict_badges_for_cross_listed_papers(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        first = _announcement("2026-11-27")
        second = _announcement("2026-11-27", "cs.AI")
        paper = _paper(1)
        claim = Claim(
            text="The result holds.",
            source="manual",
            source_ref=None,
            created_at=STAMP,
            updated_at=STAMP,
            deleted_at=None,
        )
        session.add_all((first, second, paper, claim))
        session.flush()
        version = PaperVersion(paper_id=paper.id, version=1, created_at=STAMP)
        session.add(version)
        session.flush()
        session.add_all(
            (
                _screening(paper.id, first.id, score=90, similarity=0.7, status="analysed"),
                _screening(paper.id, second.id, score=80, similarity=0.6, status="analysed"),
                Verdict(
                    paper_version_id=version.id,
                    claim_id=claim.id,
                    verdict="supports",
                    quote="the result holds in the experiment",
                    explanation="Evidence confirms the result.",
                    model="test",
                    stale_reason=None,
                    created_at=STAMP,
                ),
            )
        )

    response = signed_in.get("/digest/2026-11-27")

    assert response.text.count(f'href="/papers/{paper.id}#verdict-{claim.id}"') == 1


def test_home_shows_onboarding_steps_before_onboarding_and_the_menu_digest_leads_to_the_latest_digest(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    empty = signed_in.get("/")
    assert empty.status_code == 200
    assert "Build your research profile" in empty.text
    assert signed_in.get("/digest").headers["location"] == "/"

    with sessions.begin() as session:
        session.add(_announcement("2026-11-27"))

    assert signed_in.get("/digest").headers["location"] == "/digest/2026-11-27"


def test_digest_uses_a_constant_number_of_queries_for_500_entries(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        session.add(announcement)
        session.flush()
        for number in range(500):
            paper = _paper(number)
            session.add(paper)
            session.flush()
            session.add(_screening(paper.id, announcement.id, score=number % 101, similarity=0.7, status="scored"))

    statements: list[str] = []
    engine = sessions.kw["bind"]
    assert engine is not None

    def count_queries(*args: object) -> None:
        statements.append(str(args[2]))

    event.listen(engine, "before_cursor_execute", count_queries)
    try:
        response = signed_in.get("/digest/2026-11-27")
    finally:
        event.remove(engine, "before_cursor_execute", count_queries)

    assert response.status_code == 200
    assert "Paper 499" in response.text
    assert len(statements) <= 6


def _judged(
    paper_id: int,
    announcement_id: int,
    *,
    topic: int,
    method: int,
    grp: str,
    reason: str,
    relation: str = "same_problem",
) -> Screening:
    screening = _screening(paper_id, announcement_id, score=max(topic, method), similarity=0.5, status="scored")
    screening.topic_score = topic
    screening.method_score = method
    screening.relation = relation
    screening.grp = grp
    screening.reason = reason
    return screening


def test_digest_renders_two_groups_with_both_scores_and_a_collapsed_rest(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    """AC-14: the digest shows the review's groups, scores, reasons and order."""
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        papers = [_paper(number) for number in range(1, 7)]
        session.add(announcement)
        session.add_all(papers)
        session.flush()
        ids = [paper.id for paper in papers]
        session.add_all(
            (
                _judged(ids[0], announcement.id, topic=70, method=20, grp="direct", reason="Direct weaker."),
                _judged(ids[1], announcement.id, topic=95, method=40, grp="direct", reason="Direct stronger."),
                _judged(
                    ids[2],
                    announcement.id,
                    topic=30,
                    method=85,
                    grp="other",
                    reason="Method fit.",
                    relation="studies_method",
                ),  # fmt: skip
                _judged(
                    ids[3], announcement.id, topic=40, method=10, grp="none", reason="Off topic.", relation="unrelated"
                ),
                _screening(ids[4], announcement.id, score=None, similarity=0.4, status="ranked_only_budget"),
                _screening(ids[5], announcement.id, score=77, similarity=0.4, status="scored"),
            )
        )

    initial = signed_in.get("/digest/2026-11-27").text
    assert "Paper 4" not in initial and 'hx-trigger="toggle once"' in initial
    text = signed_in.get("/digest/2026-11-27?show_below=1").text

    direct, other, rest = (
        text.index("Directly related"),
        text.index("Related otherwise"),
        text.index("Below profile threshold (2)"),
    )
    assert direct < text.index("Paper 2") < text.index("Paper 1") < other < text.index("Paper 3") < rest
    assert text.index("Earlier scoring") < text.index("Paper 6") < rest
    for title in ("Paper 4", "Paper 5"):
        assert text.index(title) > rest
    assert "Topic match 95/100 · Method match 40/100" in text
    assert "Topic match 30/100 · Method match 85/100" in text
    assert "Direct stronger." in text
    assert "Method fit." in text
    assert "ranked only — budget reached" in text
    assert '<details class="group group-none" open>' in text
    assert "Not related to your profile" in text


def test_digest_without_placed_papers_opens_the_rest_and_marks_both_groups_empty(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        paper, old = _paper(1), _paper(2)
        session.add_all((announcement, paper, old))
        session.flush()
        session.add_all(
            (
                _judged(
                    paper.id,
                    announcement.id,
                    topic=40,
                    method=10,
                    grp="none",
                    reason="Off topic.",
                    relation="unrelated",
                ),
                _screening(old.id, announcement.id, score=None, similarity=0.5, status="ranked"),
            )
        )

    text = signed_in.get("/digest/2026-11-27?show_below=1").text

    assert text.count("Nothing in this group") == 2
    assert '<details class="group group-none" open>' in text
    assert "Below profile threshold (2)" in text
    assert "Earlier scoring" not in text
    assert "Topic match 40/100 · Method match 10/100" in text
    assert "Paper 2" in text


def test_digest_defers_below_threshold_feedback_until_the_group_is_opened(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        session.add(announcement)
        session.flush()
        for number in range(201):
            paper = _paper(number)
            session.add(paper)
            session.flush()
            session.add(_judged(paper.id, announcement.id, topic=10, method=5, grp="none", reason="Off topic."))

    initial = signed_in.get("/digest/2026-11-27")
    opened = signed_in.get("/digest/2026-11-27/below-threshold?sort=default&verdict=any")

    assert "Below profile threshold (201)" in initial.text
    assert 'hx-get="/digest/2026-11-27/below-threshold?sort=default&amp;verdict=any"' in initial.text
    assert 'href="/digest/2026-11-27?sort=default&amp;verdict=any&amp;show_below=1"' in initial.text
    assert 'action="/screenings/' not in initial.text
    assert opened.text.count('action="/screenings/') == 402


def test_digest_sort_and_verdict_filter_are_linkable(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        papers = [_paper(number) for number in range(1, 4)]
        claim = Claim(
            text="Claim",
            source="manual",
            source_ref=None,
            created_at=STAMP,
            updated_at=STAMP,
            deleted_at=None,
        )
        session.add_all((announcement, claim, *papers))
        session.flush()
        screenings = [
            _judged(papers[0].id, announcement.id, topic=70, method=90, grp="direct", reason="First."),
            _judged(papers[1].id, announcement.id, topic=80, method=40, grp="direct", reason="Second."),
            _judged(papers[2].id, announcement.id, topic=95, method=30, grp="direct", reason="Third."),
        ]
        for screening in screenings:
            screening.status = "analysed"
        session.add_all(screenings)
        versions = [PaperVersion(paper_id=paper.id, version=1, created_at=STAMP) for paper in papers]
        session.add_all(versions)
        session.flush()
        session.add_all(
            (
                Verdict(
                    paper_version_id=versions[0].id,
                    claim_id=claim.id,
                    verdict="supports",
                    quote="Evidence.",
                    explanation="Supports it.",
                    model="test",
                    stale_reason=None,
                    created_at=STAMP,
                ),
                Verdict(
                    paper_version_id=versions[2].id,
                    claim_id=claim.id,
                    verdict="contradicts",
                    quote="Evidence.",
                    explanation="Contradicts it.",
                    model="test",
                    stale_reason=None,
                    created_at=STAMP,
                ),
            )
        )

    topic_sorted = signed_in.get("/digest/2026-11-27?sort=topic&verdict=any")
    supports = signed_in.get("/digest/2026-11-27?sort=method&verdict=supports")
    without_verdict = signed_in.get("/digest/2026-11-27?sort=default&verdict=without_verdict")

    assert topic_sorted.text.index("Paper 3") < topic_sorted.text.index("Paper 2") < topic_sorted.text.index("Paper 1")
    assert 'value="method" selected' in supports.text
    assert "Paper 1" in supports.text and "Paper 2" not in supports.text and "Paper 3" not in supports.text
    assert "Paper 2" in without_verdict.text and "Paper 1" not in without_verdict.text


def test_digest_lists_rows_scored_before_two_axis_judging_in_their_own_section_above_not_relevant(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        papers = [_paper(number) for number in range(1, 4)]
        session.add(announcement)
        session.add_all(papers)
        session.flush()
        ids = [paper.id for paper in papers]
        session.add_all(
            (
                _screening(ids[0], announcement.id, score=90, similarity=0.5, status="analysed"),
                _screening(ids[1], announcement.id, score=None, similarity=0.9, status="ranked"),
                _screening(ids[2], announcement.id, score=95, similarity=0.5, status="scored"),
            )
        )

    text = signed_in.get("/digest/2026-11-27?show_below=1").text

    earlier, rest = text.index("Earlier scoring"), text.index("Below profile threshold (1)")
    assert earlier < text.index("Paper 3") < text.index("Paper 1") < rest < text.index("Paper 2")
    assert ">95/100<" in text
    assert ">90/100<" in text
    assert "analysed" in text
    assert '<details class="group group-none" open>' in text


def test_digest_keeps_the_placed_row_of_a_cross_listed_paper_over_a_later_not_relevant_row(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    """AC-14: a paper in a subscribed and a method category is shown in the group its subscribed screening earned."""
    with sessions.begin() as session:
        subscribed = _announcement("2026-11-27", category="astro-ph.CO")
        method_category = _announcement("2026-11-27", category="stat.ML")
        paper = _paper(1)
        session.add_all((subscribed, method_category, paper))
        session.flush()
        session.add(_judged(paper.id, subscribed.id, topic=80, method=60, grp="direct", reason="Subscribed fit."))
        session.flush()
        session.add(
            _judged(
                paper.id,
                method_category.id,
                topic=80,
                method=60,
                grp="none",
                reason="Method category only.",
                relation="unrelated",
            )
        )

    text = signed_in.get("/digest/2026-11-27?show_below=1").text

    assert text.count("Paper 1") == 1
    assert "Subscribed fit." in text
    assert "Method category only." not in text
    assert text.index("Directly related") < text.index("Paper 1") < text.index("Below profile threshold (0)")


def test_digest_lists_model_scored_rows_before_ranked_only_rows_in_the_same_section(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        papers = [_paper(number) for number in range(1, 5)]
        session.add(announcement)
        session.add_all(papers)
        session.flush()
        ids = [paper.id for paper in papers]
        session.add_all(
            (
                _screening(ids[0], announcement.id, score=None, similarity=0.95, status="ranked"),
                _screening(ids[1], announcement.id, score=None, similarity=0.9, status="ranked"),
                _screening(ids[2], announcement.id, score=40, similarity=0.2, status="scored"),
                _judged(
                    ids[3], announcement.id, topic=10, method=5, grp="none", reason="Off topic.", relation="unrelated"
                ),
            )
        )

    text = signed_in.get("/digest/2026-11-27?show_below=1").text

    assert text.index("Paper 3") < text.index("Paper 4") < text.index("Paper 1") < text.index("Paper 2")


def test_digest_prefers_the_model_scored_row_of_a_paper_over_a_ranked_only_one(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        first, second = _announcement("2026-11-27"), _announcement("2026-11-27", category="astro-ph.GA")
        paper, other = _paper(1), _paper(2)
        session.add_all((first, second, paper, other))
        session.flush()
        session.add_all(
            (
                _screening(paper.id, first.id, score=None, similarity=0.99, status="ranked"),
                _screening(paper.id, second.id, score=40, similarity=0.2, status="scored"),
                _screening(other.id, first.id, score=None, similarity=0.9, status="ranked"),
            )
        )

    text = signed_in.get("/digest/2026-11-27?show_below=1").text

    assert text.index("Paper 1") < text.index("Paper 2")
    assert text.count("Paper 1") == 1


def test_digest_card_of_a_failed_analysis_shows_the_reason_and_retries(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        paper = _paper(1)
        session.add_all((announcement, paper))
        session.flush()
        failed = _screening(paper.id, announcement.id, score=95, similarity=0.7, status="analysis_failed")
        failed.failure_reason = "reply_schema_mismatch"
        version = PaperVersion(paper_id=paper.id, version=1, created_at=STAMP)
        session.add_all((failed, version))
        session.flush()
        paper_id, version_id = paper.id, version.id

    page = signed_in.get("/digest/2026-11-27")

    assert "The model returned a reply in the wrong format." in page.text
    assert "Retry analysis" in page.text
    assert f'hx-post="/papers/{paper_id}/reanalyse"' in page.text

    token = csrf_from(signed_in, "/digest/2026-11-27")
    queued = signed_in.post(
        f"/papers/{paper_id}/reanalyse", data={"csrf_token": token, "confirmed": "1", "confirmed_upper": "unknown"}
    )

    assert queued.status_code == 200 and "Analysis queued" in queued.text
    with sessions() as session:
        job = session.scalars(select(Job).where(Job.type == "analyse_paper")).one()
        assert job.payload == f'{{"paper_version_id":{version_id},"screening_id":1}}'
        screening = session.scalars(select(Screening)).one()
        assert screening.status == "analysis_queued"


def test_digest_card_of_an_old_failed_analysis_without_a_reason_still_offers_a_retry(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        paper = _paper(1)
        session.add_all((announcement, paper))
        session.flush()
        session.add(_screening(paper.id, announcement.id, score=95, similarity=0.7, status="analysis_failed"))

    page = signed_in.get("/digest/2026-11-27")

    assert "The analysis failed." in page.text and "Retry analysis" in page.text
