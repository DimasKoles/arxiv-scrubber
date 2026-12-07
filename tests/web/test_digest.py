"""Digest pages (AC-08, AC-09, AC-14)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Announcement, Paper, Screening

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

    response = signed_in.get("/digest/2026-11-27")

    assert response.status_code == 200
    assert response.text.count("Paper 1") == 1
    assert response.text.index("Paper 1") < response.text.index("Paper 2")
    assert "100" in response.text
    assert "100" in response.text
    assert "Matches your research." in response.text
    assert "https://arxiv.org/abs/2611.00001" in response.text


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

    assert "Today's announcement is being processed" in processing.text
    assert 'id="digest-status"' in processing.text
    assert "arXiv unavailable, will retry" in unavailable.text
    assert "No announcement today" in no_announcement.text
    assert "No announcement today" in absent_day.text


def test_digest_marks_days_restored_from_the_export_api(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        announcement = _announcement("2026-11-27")
        announcement.source = "backfill"
        session.add(announcement)

    response = signed_in.get("/digest/2026-11-27")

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

    response = signed_in.get("/digest/2026-11-27")

    assert "Budget reached" in response.text
    assert "ranked only — budget reached" in response.text
    assert "screened only — budget reached" in response.text


def test_home_redirects_to_latest_digest_or_shows_profile_empty_state(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    empty = signed_in.get("/")
    assert empty.status_code == 200
    assert "Build your research profile" in empty.text

    with sessions.begin() as session:
        session.add(_announcement("2026-11-27"))

    latest = signed_in.get("/")
    assert latest.status_code == 303
    assert latest.headers["location"] == "/digest/2026-11-27"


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
    assert len(statements) <= 4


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

    text = signed_in.get("/digest/2026-11-27").text

    direct, other, rest = (
        text.index("Directly related"),
        text.index("Related otherwise"),
        text.index("Not relevant (2)"),
    )
    assert direct < text.index("Paper 2") < text.index("Paper 1") < other < text.index("Paper 3") < rest
    assert text.index("Earlier scoring") < text.index("Paper 6") < rest
    for title in ("Paper 4", "Paper 5"):
        assert text.index(title) > rest
    assert "Topic 95 · Method 40" in text
    assert "Topic 30 · Method 85" in text
    assert "Direct stronger." in text
    assert "Method fit." in text
    assert "ranked only — budget reached" in text
    assert '<details class="group group-none">' in text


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

    text = signed_in.get("/digest/2026-11-27").text

    assert text.count("Nothing in this group") == 2
    assert '<details class="group group-none" open>' in text
    assert "Not relevant (2)" in text
    assert "Earlier scoring" not in text
    assert "Topic 40 · Method 10" in text
    assert "Paper 2" in text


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

    text = signed_in.get("/digest/2026-11-27").text

    earlier, rest = text.index("Earlier scoring"), text.index("Not relevant (1)")
    assert earlier < text.index("Paper 3") < text.index("Paper 1") < rest < text.index("Paper 2")
    assert ">95<" in text
    assert ">90<" in text
    assert "analysed" in text
    assert '<details class="group group-none">' in text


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

    text = signed_in.get("/digest/2026-11-27").text

    assert text.count("Paper 1") == 1
    assert "Subscribed fit." in text
    assert "Method category only." not in text
    assert text.index("Directly related") < text.index("Paper 1") < text.index("Not relevant (0)")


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

    text = signed_in.get("/digest/2026-11-27").text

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

    text = signed_in.get("/digest/2026-11-27").text

    assert text.index("Paper 1") < text.index("Paper 2")
    assert text.count("Paper 1") == 1
