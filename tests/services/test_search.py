"""On-demand searches persist papers and use the screening budget rules."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv import ArxivUnavailable
from arxiv_scrubber.adapters.arxiv.source import PaperMeta
from arxiv_scrubber.adapters.embed import FakeEmbedder
from arxiv_scrubber.adapters.llm.client import LimitReached, Usage
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Action,
    Job,
    Judgement,
    Paper,
    ProfileCategory,
    ProfileTopic,
    Screening,
    Search,
    Setting,
)
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.actions import action_context
from arxiv_scrubber.services.profile import fingerprint
from arxiv_scrubber.services.search import run_search, start_search
from arxiv_scrubber.worker.registry import HANDLERS, Deps

NOW = datetime(2026, 4, 2, 12, 0, tzinfo=UTC)
STAMP = "2026-01-01T00:00:00Z"


@contextmanager
def _tx(sessions: sessionmaker[Session]) -> Iterator[Session]:
    with sessions() as session:
        yield session
        session.commit()


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=100,
                model_screen="screen-model",
                top_n=2,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=4,
                updated_at=STAMP,
            )
        )
        session.add(ProfileCategory(category="cs.AI", created_at=STAMP))
        session.add(ProfileTopic(kind="topic", text="quantum", created_at=STAMP, updated_at=STAMP))
    return sessions


class _Source:
    def list_period(self, category: str, start: date, end: date) -> Iterator[PaperMeta]:
        assert (category, start, end) == ("cs.AI", date(2026, 1, 1), date(2026, 4, 1))
        yield PaperMeta(
            arxiv_id="2601.00001",
            version=1,
            title="Quantum result",
            abstract="A quantum study",
            authors=["Ada"],
            categories=["cs.AI"],
            submitted_at=datetime(2026, 1, 2, tzinfo=UTC),
        )
        yield PaperMeta(
            arxiv_id="2601.00002",
            version=1,
            title="Classical result",
            abstract="A classical study",
            authors=["Bob"],
            categories=["cs.AI"],
            submitted_at=datetime(2026, 1, 3, tzinfo=UTC),
        )


class _PartialFailureSource:
    def list_period(self, category: str, start: date, end: date) -> Iterator[PaperMeta]:
        assert (category, start, end) == ("cs.AI", date(2026, 1, 1), date(2026, 4, 1))
        yield PaperMeta(
            arxiv_id="2601.00001",
            version=1,
            title="Quantum result",
            abstract="A quantum study",
            authors=["Ada"],
            categories=["cs.AI"],
            submitted_at=datetime(2026, 1, 2, tzinfo=UTC),
        )
        raise ArxivUnavailable("arXiv is unavailable")


def _judged(version_id: int, relation: str, topic: int, reason: str) -> dict[str, object]:
    return {
        "id": version_id,
        "topic": topic,
        "method": 10,
        "relation": relation,
        "reason": reason,
        "needs_full_text": False,
    }


def test_search_job_persists_period_papers_then_scores_the_top_candidates(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = FakeChatModel(
        [
            (
                {
                    "papers": [
                        _judged(1, "same_problem", 90, "Directly relevant."),
                        _judged(2, "neighbouring_topic", 45, "Somewhat related."),
                    ]
                },
                Usage(1, 1, 10),
            )
        ],
        prices={"screen-model": 10},
    )
    with _tx(sessions) as session:
        search = start_search(session, date(2026, 1, 1), date(2026, 4, 1), now=NOW)
        search_job = session.scalar(select(Job).where(Job.type == "search"))
        assert search_job is not None
        action = session.scalars(select(Action).where(Action.kind == "period_search")).one()
        assert action.unit_count is None
        with action_context(search_job.action_id):
            run_search(session, search.id, source=_Source(), now=NOW)
        assert action.unit_count == 2
        screen_job = session.scalar(select(Job).where(Job.idempotency_key == f"screen:search:{search.id}"))
        assert screen_job is not None
        deps = Deps(arxiv=None, llm=llm, embedder=FakeEmbedder(), clock=lambda: NOW)
        HANDLERS["screen"](session, screen_job, deps)

    with _tx(sessions) as session:
        search = session.get(Search, 1)
        assert search is not None and search.status == "ready"
        screenings = list(session.scalars(select(Screening).where(Screening.search_id == search.id)))
        assert len(screenings) == 2
        assert {screening.reason for screening in screenings} == {"Directly relevant.", "Somewhat related."}
        assert all(screening.status == "scored" for screening in screenings)
        assert {screening.grp for screening in screenings} == {"direct", "none"}
        assert session.scalars(select(Job).where(Job.type == "analyse_paper")).all() == []
    assert len(llm.calls) == 1


def test_search_failure_screens_papers_fetched_before_arxiv_becomes_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = _sessions(tmp_path)
    monkeypatch.setattr("arxiv_scrubber.services.search.time.sleep", lambda _: None)
    llm = FakeChatModel(
        [({"papers": [_judged(1, "same_problem", 90, "Directly relevant.")]}, Usage(1, 1, 10))],
        prices={"screen-model": 10},
    )
    with _tx(sessions) as session:
        search = start_search(session, date(2026, 1, 1), date(2026, 4, 1), now=NOW)
        run_search(session, search.id, source=_PartialFailureSource(), now=NOW)
        screen_job = session.scalar(select(Job).where(Job.idempotency_key == f"screen:search:{search.id}"))
        assert screen_job is not None
        HANDLERS["screen"](session, screen_job, Deps(arxiv=None, llm=llm, embedder=FakeEmbedder(), clock=lambda: NOW))

    with _tx(sessions) as session:
        search = session.get(Search, 1)
        assert search is not None
        assert search.status == "failed"
        assert search.last_error == "arXiv is unavailable"
        assert len(session.scalars(select(Paper)).all()) == 1
        screenings = list(session.scalars(select(Screening).where(Screening.search_id == search.id)))
        assert len(screenings) == 1
        assert screenings[0].reason == "Directly relevant."


def test_starting_the_same_running_search_reuses_its_job(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        first = start_search(session, date(2026, 1, 1), date(2026, 4, 1), now=NOW)
        second = start_search(session, date(2026, 1, 1), date(2026, 4, 1), now=NOW)
        assert second.id == first.id
        assert session.scalars(select(Job).where(Job.type == "search")).all()
        assert len(session.scalars(select(Job).where(Job.type == "search")).all()) == 1


def test_search_at_a_provider_limit_shows_the_judgements_already_paid_for(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = FakeChatModel([LimitReached("quota")], prices={"screen-model": 10})
    with _tx(sessions) as session:
        search = start_search(session, date(2026, 1, 1), date(2026, 4, 1), now=NOW)
        run_search(session, search.id, source=_Source(), now=NOW)
        screen_job = session.scalar(select(Job).where(Job.idempotency_key == f"screen:search:{search.id}"))
        assert screen_job is not None
        # Paper 1 was judged and committed before the limit hit; paper 2 was not.
        session.add(
            Judgement(
                paper_version_id=1,
                profile_fingerprint=fingerprint(session),
                topic_score=90,
                method_score=10,
                relation="same_problem",
                reason="Paid before the limit.",
                full_text_read=0,
                created_at=STAMP,
            )
        )
        HANDLERS["screen"](session, screen_job, Deps(arxiv=None, llm=llm, embedder=FakeEmbedder(), clock=lambda: NOW))

    with _tx(sessions) as session:
        search = session.get(Search, 1)
        assert search is not None and search.last_error
        rows = {s.paper_id: s for s in session.scalars(select(Screening).where(Screening.search_id == 1))}
        assert (rows[1].status, rows[1].grp, rows[1].reason) == ("scored", "direct", "Paid before the limit.")
        assert rows[2].status == "not_judged_limit"
