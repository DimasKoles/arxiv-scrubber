"""Search form and result pages."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Job,
    Paper,
    ProfileMethodCategory,
    RoleBinding,
    Screening,
    Search,
)

from .web_helpers import add_working_connection, csrf_from


def _form(client: TestClient, **values: str) -> dict[str, str]:
    return {
        "csrf_token": csrf_from(client, "/search"),
        "period_start": "2026-01-01",
        "period_end": "2026-04-01",
    } | values


def test_search_form_has_an_indeterminate_progress_line_and_disables_submission(signed_in: TestClient) -> None:
    page = signed_in.get("/search")

    assert "data-submit-progress" in page.text
    assert "disabled = true" in page.text
    assert '<progress aria-label="Rank papers"></progress>' in page.text


def test_long_period_is_rejected_without_creating_a_search(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    response = signed_in.post("/search", data=_form(signed_in, period_end="2027-01-02"))

    assert response.status_code == 422
    assert "At most 12 months" in response.text
    assert "protects your spending budget" in response.text
    with sessions() as session:
        assert session.scalars(select(Search)).all() == []
        assert session.scalars(select(Job).where(Job.type == "search")).all() == []


def test_search_result_renders_ranked_entries_and_polls_while_running(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    add_working_connection(sessions)
    response = signed_in.post("/search", data=_form(signed_in))
    assert response.status_code == 303
    assert response.headers["location"] == "/search/1"

    with sessions.begin() as session:
        paper = Paper(
            arxiv_id="2601.00001",
            latest_version=1,
            title="A ranked paper",
            abstract="Abstract",
            authors="[]",
            categories='["astro-ph.CO"]',
            submitted_at="2026-01-02T00:00:00Z",
            created_at="2026-01-02T00:00:00Z",
            updated_at="2026-01-02T00:00:00Z",
        )
        session.add(paper)
        session.flush()
        session.add(
            Screening(
                paper_id=paper.id,
                search_id=1,
                paper_version=1,
                rank_similarity=0.9,
                score=92,
                reason="Matches your topic.",
                status="scored",
                created_at="2026-01-02T00:00:00Z",
                updated_at="2026-01-02T00:00:00Z",
            )
        )

    running = signed_in.get("/search/1")
    assert running.status_code == 200
    assert 'id="search-status"' in running.text
    assert 'hx-trigger="every 3s"' in running.text

    with sessions.begin() as session:
        search = session.get(Search, 1)
        assert search is not None
        search.status = "ready"
        search.finished_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    result = signed_in.get("/search/1")
    assert result.status_code == 200
    assert "A ranked paper" in result.text
    assert "Matches your topic." in result.text
    assert 'hx-trigger="every 3s"' not in result.text


def test_failed_search_renders_partial_ranked_entries(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    add_working_connection(sessions)
    response = signed_in.post("/search", data=_form(signed_in))
    assert response.status_code == 303

    with sessions.begin() as session:
        search = session.get(Search, 1)
        assert search is not None
        search.status = "failed"
        search.last_error = "arXiv is unavailable"
        paper = Paper(
            arxiv_id="2601.00001",
            latest_version=1,
            title="A partially fetched paper",
            abstract="Abstract",
            authors="[]",
            categories='["astro-ph.CO"]',
            submitted_at="2026-01-02T00:00:00Z",
            created_at="2026-01-02T00:00:00Z",
            updated_at="2026-01-02T00:00:00Z",
        )
        session.add(paper)
        session.flush()
        session.add(
            Screening(
                paper_id=paper.id,
                search_id=search.id,
                paper_version=1,
                rank_similarity=0.9,
                score=92,
                reason="Matches your topic.",
                status="scored",
                created_at="2026-01-02T00:00:00Z",
                updated_at="2026-01-02T00:00:00Z",
            )
        )

    result = signed_in.get("/search/1")
    assert result.status_code == 200
    assert "arXiv is unavailable" in result.text
    assert "A partially fetched paper" in result.text
    assert "Matches your topic." in result.text


def test_search_result_uses_the_same_groups_and_scores_as_the_review(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    """AC-14: on-demand search results are grouped by topic and method score."""
    add_working_connection(sessions)
    assert signed_in.post("/search", data=_form(signed_in)).status_code == 303
    stamp = "2026-01-02T00:00:00Z"
    with sessions.begin() as session:
        search = session.get(Search, 1)
        assert search is not None
        search.status = "ready"
        rows = (
            ("Direct paper", "direct", 80, 30, 80),
            ("Other paper", "other", 20, 90, 90),
            ("Hidden paper", "none", 30, 10, 30),
            ("Old paper", None, None, None, 55),
        )
        for number, (title, grp, topic, method, score) in enumerate(rows, start=1):
            paper = Paper(
                arxiv_id=f"2601.0000{number}",
                latest_version=1,
                title=title,
                abstract="Abstract",
                authors="[]",
                categories='["astro-ph.CO"]',
                submitted_at=stamp,
                created_at=stamp,
                updated_at=stamp,
            )
            session.add(paper)
            session.flush()
            session.add(
                Screening(
                    paper_id=paper.id,
                    search_id=1,
                    paper_version=1,
                    rank_similarity=0.5,
                    score=score,
                    topic_score=topic,
                    method_score=method,
                    grp=grp,
                    relation="neighbouring_topic" if title == "Hidden paper" else None,
                    reason=f"{title} reason.",
                    status="scored",
                    created_at=stamp,
                    updated_at=stamp,
                )
            )

    text = signed_in.get("/search/1").text

    direct, other, rest = (
        text.index("Directly related"),
        text.index("Related otherwise"),
        text.index("Below profile threshold (2)"),
    )
    assert direct < text.index("Direct paper") < other < text.index("Other paper") < rest
    assert text.index("Hidden paper") > rest
    assert text.index("Old paper") > rest
    assert "Topic match 80/100 · Method match 30/100" in text
    assert "Topic match 20/100 · Method match 90/100" in text
    assert "Other paper reason." in text
    assert "Neighbouring topic, not your research question" in text
    assert ">55/100<" in text


def test_search_result_uses_the_stored_relation_not_current_method_categories_for_below_threshold_reason(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    add_working_connection(sessions)
    assert signed_in.post("/search", data=_form(signed_in)).status_code == 303
    stamp = "2026-01-02T00:00:00Z"
    with sessions.begin() as session:
        search = session.get(Search, 1)
        assert search is not None
        search.status = "ready"
        session.add(ProfileMethodCategory(category="stat.ML", created_at=stamp))
        paper = Paper(
            arxiv_id="2601.00001",
            latest_version=1,
            title="Historical search paper",
            abstract="Abstract",
            authors="[]",
            categories='["stat.ML"]',
            submitted_at=stamp,
            created_at=stamp,
            updated_at=stamp,
        )
        session.add(paper)
        session.flush()
        session.add(
            Screening(
                paper_id=paper.id,
                search_id=search.id,
                paper_version=1,
                rank_similarity=0.5,
                score=90,
                topic_score=90,
                method_score=90,
                grp="none",
                relation="neighbouring_topic",
                status="scored",
                created_at=stamp,
                updated_at=stamp,
            )
        )

    text = signed_in.get("/search/1").text

    assert "Neighbouring topic, not your research question" in text
    assert "This method category includes only papers that study the method" not in text


def test_search_result_lists_model_scored_rows_before_ranked_only_rows_in_similarity_order(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    add_working_connection(sessions)
    signed_in.post("/search", data=_form(signed_in))
    stamp = "2026-01-02T00:00:00Z"
    with sessions.begin() as session:
        papers = [
            Paper(
                arxiv_id=f"2601.0000{number}",
                latest_version=1,
                title=f"Search paper {number}",
                abstract="Abstract",
                authors="[]",
                categories='["astro-ph.CO"]',
                submitted_at=stamp,
                created_at=stamp,
                updated_at=stamp,
            )
            for number in range(1, 4)
        ]
        session.add_all(papers)
        session.flush()
        for paper, score, similarity, status in zip(
            papers, (None, None, 40), (0.9, 0.95, 0.2), ("ranked", "ranked", "scored"), strict=True
        ):
            session.add(
                Screening(
                    paper_id=paper.id,
                    search_id=1,
                    paper_version=1,
                    rank_similarity=similarity,
                    score=score,
                    reason="Reason.",
                    status=status,
                    created_at=stamp,
                    updated_at=stamp,
                )
            )
        search = session.get(Search, 1)
        assert search is not None
        search.status = "ready"

    text = signed_in.get("/search/1").text

    assert text.index("Search paper 3") < text.index("Search paper 2") < text.index("Search paper 1")


def test_search_ended_at_a_provider_limit_says_so_and_can_be_rerun(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    add_working_connection(sessions)
    assert signed_in.post("/search", data=_form(signed_in)).status_code == 303
    with sessions.begin() as session:
        search = session.get(Search, 1)
        assert search is not None
        search.status, search.last_error = "ready", "The model limit was reached."

    assert "The model limit was reached." in signed_in.get("/search/1").text


def test_search_start_refuses_a_missing_role_and_names_it(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add(RoleBinding(role="reading", connection_id=1, model="m", evaluated=1))
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="openai",
                label="Reader",
                base_url=None,
                api_key="k",
                cost_class="free",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )

    response = signed_in.post("/search", data=_form(signed_in))

    assert response.status_code == 422
    assert 'id="model-notice"' in response.text
    assert "paper judging" in response.text and 'href="/connections"' in response.text
    with sessions() as session:
        assert session.scalars(select(Search)).all() == []


def test_search_form_blocks_submit_before_the_form_while_a_model_is_not_connected(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    blocked = signed_in.get("/search").text

    assert 'id="model-notice"' in blocked
    assert "No model is connected for: paper judging" in blocked
    assert '<a class="button" href="/connections">Connect a model</a>' in blocked
    assert '<button type="submit" disabled aria-describedby="model-notice">Rank papers</button>' in blocked

    add_working_connection(sessions)
    ready = signed_in.get("/search").text
    assert "model-notice" not in ready
    assert '<button type="submit">Rank papers</button>' in ready


def test_search_notice_names_an_unbound_role_and_a_paused_limit(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add(
            AIConnection(
                kind="api",
                preset="openai",
                label="Unused",
                base_url="https://api.example.test/v1",
                api_key="key",
                cost_class="free",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )

    unbound = signed_in.get("/search").text
    assert "paper judging has no working connection" in unbound
    assert 'href="/connections/roles"' in unbound

    add_working_connection(sessions)
    with sessions.begin() as session:
        session.execute(
            update(AIConnection)
            .where(AIConnection.label == "api.example.test")
            .values(unavailable_until="2999-01-01T00:00:00Z")
        )

    paused = signed_in.get("/search").text
    assert "paper judging is waiting for the daily limit of api.example.test to reset" in paused
    assert 'href="/connections/roles"' in paused
    assert 'action="/connections/1/roles/judging/add-suggested-backup"' in paused
