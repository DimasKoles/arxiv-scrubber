"""Screening pipeline tests: free ranking, budgeted scoring, feedback, analysis queueing."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable, FullText
from arxiv_scrubber.adapters.embed import FakeEmbedder
from arxiv_scrubber.adapters.llm.client import (
    LimitReached,
    ModelOutputInvalid,
    ProviderUnavailable,
    SignInExpired,
    Usage,
)
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Announcement,
    AnnouncementPaper,
    Claim,
    Feedback,
    Job,
    Paper,
    PaperVersion,
    ProfileMethodCategory,
    ProfileTopic,
    RoleBinding,
    Screening,
    Search,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.cli_runner.client import RunnerError
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.judge import JUDGE_BATCH_SIZE
from arxiv_scrubber.services.ranking import cosine, feedback_adjustment, shown_relevance
from arxiv_scrubber.services.screen import embed_profile, screen_announcement, screen_search
from arxiv_scrubber.worker.registry import HANDLERS, Deps, JobPaused

NOW = datetime(2026, 1, 2, 6, 0, tzinfo=UTC)
STAMP = "2026-01-01T00:00:00Z"
EMBEDDER = FakeEmbedder()
PRICE = 10
USAGE = Usage(prompt_tokens=1, completion_tokens=1, cost_micros=PRICE)
T = TypeVar("T", bound=BaseModel)
WORDS = ["quantum", "graph", "protein", "galaxy", "market", "neuron", "ocean", "laser", "enzyme", "robot"]


@contextmanager
def _tx(sessions: sessionmaker[Session]) -> Iterator[Session]:
    """A session committed on success; paid calls commit mid-way, which `sessions.begin()` forbids."""
    with sessions() as session:
        yield session
        session.commit()


def _sessions(
    tmp_path: Path, *, budget: int = 10_000, top_n: int = 40, model: str | None = "screen-model"
) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=budget,
                model_screen=model,
                top_n=top_n,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=3,
                updated_at=STAMP,
            )
        )
        session.add(
            Announcement(
                announce_date="2026-01-02",
                category="cs.AI",
                status="processing",
                attempts=0,
                created_at=STAMP,
            )
        )
    return sessions


def _add_papers(session: Session, count: int, *, start: int = 0) -> list[Paper]:
    papers = []
    for index in range(start, start + count):
        word = WORDS[index % len(WORDS)]
        paper = Paper(
            arxiv_id=f"2601.{index:05d}",
            latest_version=1,
            title=f"{word} study {index}",
            abstract=f"{word} {word} analysis number {index}",
            authors="[]",
            categories="[]",
            created_at=STAMP,
            updated_at=STAMP,
        )
        session.add(paper)
        session.flush()
        session.add(PaperVersion(paper_id=paper.id, version=1, created_at=STAMP))
        session.add(AnnouncementPaper(announcement_id=1, paper_id=paper.id, kind="new"))
        papers.append(paper)
    session.flush()
    return papers


def _profile(session: Session, *topics: str) -> None:
    for text in topics:
        session.add(ProfileTopic(kind="topic", text=text, created_at=STAMP, updated_at=STAMP))
    session.flush()
    embed_profile(session, EMBEDDER)


class JudgingModel:
    """Answer every judge request from a rule on the numbered paper ids, like a model reading the batch."""

    def __init__(self, rule: Callable[[int], dict[str, object]], *, prices: dict[str, int] | None = None) -> None:
        self._rule = rule
        self._prices = prices or {"screen-model": PRICE}
        self.calls: list[str] = []

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        del prompt_chars, max_tokens
        return self._prices.get(model)

    def complete_json(
        self, *, model: str, system: str, user: str, schema: type[T], max_tokens: int, repair_of: str | None = None
    ) -> tuple[T, Usage]:
        del model, system, max_tokens, repair_of
        self.calls.append(user)
        ids = [int(match) for match in re.findall(r"^id=(\d+)$", user, flags=re.MULTILINE)]
        return schema.model_validate({"papers": [{"id": i, **self._rule(i)} for i in ids]}), USAGE


def _answer(
    relation: str = "same_problem", topic: int = 80, method: int = 10, *, full: bool = False
) -> dict[str, object]:
    return {
        "topic": topic,
        "method": method,
        "relation": relation,
        "reason": f"{relation}",
        "needs_full_text": full,
        "matched_method": None,
    }


def _by_parity(version_id: int) -> dict[str, object]:
    """Odd versions are the researcher's problem, versions divisible by 3 study a method, the rest are unrelated."""
    if version_id % 2:
        return _answer("same_problem", 90, 10)
    if version_id % 3 == 0:
        return _answer("studies_method", 20, 80)
    return _answer("unrelated", 5, 5)


def _no_text(arxiv_id: str, version: int) -> FullText:
    raise ArxivUnavailable("no full text in this test")


def _screen(session: Session, llm: Any, *, announcement_id: int = 1, **options: Any) -> None:
    screen_announcement(session, announcement_id, embedder=EMBEDDER, llm=llm, now=NOW, full_text=_no_text, **options)


def test_judges_papers_stores_scores_and_groups_and_queues_analysis_for_direct_and_other(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = JudgingModel(_by_parity)
    with _tx(sessions) as session:
        _add_papers(session, 10)
        _profile(session, "quantum graph")
        _screen(session, llm)

    with _tx(sessions) as session:
        screenings = {s.paper_id: s for s in session.scalars(select(Screening))}
        assert len(screenings) == 10
        assert {s.status for s in screenings.values() if s.grp != "none"} == {"analysis_queued"}
        for paper_id, screening in screenings.items():
            expected = {"same_problem": "direct", "studies_method": "other", "unrelated": "none"}[
                str(_by_parity(paper_id)["relation"])
            ]
            assert screening.grp == expected
            assert screening.topic_score == _by_parity(paper_id)["topic"]
            assert screening.method_score == _by_parity(paper_id)["method"]
            assert screening.score == max(screening.topic_score or 0, screening.method_score or 0)
            assert screening.relation == _by_parity(paper_id)["relation"]
            assert screening.reason == screening.relation
            assert screening.full_text_read == 0
        queued = list(session.scalars(select(Job).where(Job.type == "analyse_paper").order_by(Job.id)))
        order = [screenings_by_id for screenings_by_id in (json.loads(j.payload)["screening_id"] for j in queued)]
        by_id = {s.id: s for s in screenings.values()}
        assert {by_id[i].grp for i in order} == {"direct", "other"}
        assert len(order) == sum(1 for s in screenings.values() if s.grp != "none")
        keys = [
            (-max(by_id[i].topic_score or 0, by_id[i].method_score or 0), -(by_id[i].topic_score or 0)) for i in order
        ]
        assert keys == sorted(keys)
        announcement = session.get(Announcement, 1)
        assert announcement is not None and announcement.status == "ready"
    assert len(llm.calls) == 2


def test_announcement_above_the_cap_judges_the_top_papers_and_ranks_the_rest(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=1_000_000)
    llm = JudgingModel(lambda _: _answer("unrelated", 5, 5))
    with _tx(sessions) as session:
        _add_papers(session, 200)
        _profile(session, "quantum graph")
        _screen(session, llm)

    with _tx(sessions) as session:
        screenings = list(session.scalars(select(Screening)))
        judged = [s for s in screenings if s.status == "scored"]
        ranked = [s for s in screenings if s.status == "ranked"]
        assert (len(judged), len(ranked)) == (150, 50)
        assert min(s.rank_similarity for s in judged) >= max(s.rank_similarity for s in ranked)
        assert all(s.grp is None and s.topic_score is None and s.reason is None for s in ranked)
    assert len(llm.calls) == 19


def test_budget_reached_mid_judging_leaves_the_rest_ranked_only_budget(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=PRICE)
    llm = JudgingModel(lambda _: _answer("unrelated", 5, 5))
    with _tx(sessions) as session:
        _add_papers(session, 20)
        _profile(session, "quantum graph")
        _screen(session, llm)

    with _tx(sessions) as session:
        statuses = [s.status for s in session.scalars(select(Screening).order_by(Screening.rank_similarity.desc()))]
        assert statuses == ["scored"] * 8 + ["ranked_only_budget"] * 12
        total = sum(e.actual_micros or 0 for e in session.scalars(select(SpendEntry)))
        assert total == PRICE
        announcement = session.get(Announcement, 1)
        assert announcement is not None and announcement.status == "ready"


def test_full_text_judgement_is_stored_with_its_flag(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    asked: list[int] = []

    def rule(version_id: int) -> dict[str, object]:
        asked.append(version_id)
        return _answer("same_problem", 85, 10, full=asked.count(version_id) == 1)

    with _tx(sessions) as session:
        _add_papers(session, 1)
        _profile(session, "quantum")
        screen_announcement(
            session,
            1,
            embedder=EMBEDDER,
            llm=JudgingModel(rule),
            now=NOW,
            full_text=lambda arxiv_id, version: FullText(source="html", text="the whole paper"),
        )

    with _tx(sessions) as session:
        screening = session.scalars(select(Screening)).one()
        assert (screening.full_text_read, screening.grp, screening.status) == (1, "direct", "analysis_queued")
        assert screening.reason is not None and screening.reason.endswith("Full text read.")


def test_the_matched_method_of_a_judgement_is_copied_to_the_screening(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)

    def rule(version_id: int) -> dict[str, object]:
        if version_id == 1:
            return {**_answer("studies_method", 20, 80), "matched_method": " Low-Rank Adaptation"}
        if version_id == 2:
            return {**_answer("studies_method", 20, 80), "matched_method": "not a profile method"}
        return _answer("studies_method", 20, 80)

    with _tx(sessions) as session:
        _add_papers(session, 3)
        _profile(session, "quantum")
        session.add(ProfileTopic(kind="method", text="low-rank adaptation", created_at=STAMP, updated_at=STAMP))
        session.flush()
        _screen(session, JudgingModel(rule))

    with _tx(sessions) as session:
        found = {s.paper_id: s.matched_method for s in session.scalars(select(Screening))}
        assert found == {1: "low-rank adaptation", 2: None, 3: None}


def test_a_reused_judgement_without_the_matched_method_leaves_the_screening_empty(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        _add_papers(session, 1)
        _profile(session, "quantum")
        session.add(ProfileTopic(kind="method", text="low-rank adaptation", created_at=STAMP, updated_at=STAMP))
        session.flush()
        _screen(session, JudgingModel(lambda _: {**_answer("studies_method", 20, 80)}))
        screening = session.scalars(select(Screening)).one()
        screening.status = "ranked"  # re-screened under the same profile: the stored judgement is reused
        screening.matched_method = "stale"
        session.flush()
        llm = JudgingModel(lambda _: _answer("unrelated", 1, 1))
        _screen(session, llm)

    with _tx(sessions) as session:
        screening = session.scalars(select(Screening)).one()
        assert (screening.relation, screening.matched_method) == ("studies_method", None)
    assert llm.calls == []


def test_no_model_leaves_papers_ranked_and_digest_ready(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, model=None)
    llm = JudgingModel(_by_parity)
    with _tx(sessions) as session:
        _add_papers(session, 5)
        _profile(session, "quantum")
        _screen(session, llm)
        _screen(session, None)

    with _tx(sessions) as session:
        assert {s.status for s in session.scalars(select(Screening))} == {"ranked"}
        announcement = session.get(Announcement, 1)
        assert announcement is not None and announcement.status == "ready"
    assert llm.calls == []


def test_empty_profile_ranks_everything_at_zero(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        _add_papers(session, 3)
        _profile(session)
        _screen(session, None)

    with _tx(sessions) as session:
        screenings = list(session.scalars(select(Screening)))
        assert len(screenings) == 3
        assert {s.rank_similarity for s in screenings} == {0.0}
        assert {s.status for s in screenings} == {"ranked"}


def test_invalid_reply_keeps_the_paper_ranked_and_the_digest_ready(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    invalid = ModelOutputInvalid(USAGE, "not json")
    llm = FakeChatModel([invalid] * 4, prices={"screen-model": PRICE})
    with _tx(sessions) as session:
        _add_papers(session, 1)
        _profile(session, "quantum")
        _screen(session, llm)

    with _tx(sessions) as session:
        assert {s.status for s in session.scalars(select(Screening))} == {"ranked"}
        announcement = session.get(Announcement, 1)
        assert announcement is not None and announcement.status == "ready"


def test_provider_failure_stops_paid_judging_and_keeps_ranking(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = FakeChatModel([ProviderUnavailable("down", never_billed=True)], prices={"screen-model": PRICE})
    with _tx(sessions) as session:
        _add_papers(session, 3)
        _profile(session, "quantum")
        _screen(session, llm)

    with _tx(sessions) as session:
        assert {s.status for s in session.scalars(select(Screening))} == {"ranked"}
        assert {e.status for e in session.scalars(select(SpendEntry))} == {"released"}
        announcement = session.get(Announcement, 1)
        assert announcement is not None and announcement.status == "ready"
    assert len(llm.calls) == 1


def test_rerun_does_not_pay_again_for_judged_papers(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = JudgingModel(_by_parity)
    with _tx(sessions) as session:
        _add_papers(session, 3)
        _profile(session, "quantum")
        _screen(session, llm)
        _screen(session, llm)
    assert len(llm.calls) == 1


def _method_category(session: Session, *, methods: bool = True) -> None:
    session.add(ProfileMethodCategory(category="stat.ME", created_at=STAMP))
    session.add(
        Announcement(announce_date="2026-01-02", category="stat.ME", status="processing", attempts=0, created_at=STAMP)
    )
    if methods:
        session.add(ProfileTopic(kind="method", text="quantum sampling", created_at=STAMP, updated_at=STAMP))
    session.flush()


def test_method_category_paper_is_placed_only_when_it_studies_a_method(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)

    def rule(version_id: int) -> dict[str, object]:
        if version_id % 2:
            return _answer("studies_method", 20, 85)
        return _answer("same_problem", 95, 10)

    with _tx(sessions) as session:
        _method_category(session)
        papers = _add_papers(session, 4)
        for paper in papers:
            link = session.get(AnnouncementPaper, (1, paper.id))
            assert link is not None
            link.announcement_id = 2
        session.flush()
        _profile(session, "quantum graph")
        _screen(session, JudgingModel(rule), announcement_id=2)

    with _tx(sessions) as session:
        groups = {s.paper_id: s.grp for s in session.scalars(select(Screening))}
        assert groups == {1: "other", 2: "none", 3: "other", 4: "none"}
        queued = {json.loads(j.payload)["paper_version_id"] for j in session.scalars(select(Job))}
        assert queued == {1, 3}


def test_method_category_without_methods_judges_nothing(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = JudgingModel(_by_parity)
    with _tx(sessions) as session:
        _method_category(session, methods=False)
        for paper in _add_papers(session, 3):
            link = session.get(AnnouncementPaper, (1, paper.id))
            assert link is not None
            link.announcement_id = 2
        session.flush()
        _profile(session, "quantum graph")
        _screen(session, llm, announcement_id=2)

    with _tx(sessions) as session:
        assert {(s.status, s.grp) for s in session.scalars(select(Screening))} == {("ranked", None)}
        assert session.scalars(select(Job)).all() == []
        announcement = session.get(Announcement, 2)
        assert announcement is not None and announcement.status == "ready"
    assert llm.calls == []


def test_method_category_prefilter_keeps_the_top_papers_and_those_above_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = _sessions(tmp_path)
    monkeypatch.setattr("arxiv_scrubber.services.screen.METHOD_PREFILTER", 2)
    llm = JudgingModel(lambda _: _answer("unrelated", 5, 5))
    with _tx(sessions) as session:
        _method_category(session)
        for paper in _add_papers(session, 6):  # "quantum", "graph", "protein", ... one word each
            link = session.get(AnnouncementPaper, (1, paper.id))
            assert link is not None
            link.announcement_id = 2
        session.flush()
        _profile(session, "quantum graph")
        _screen(session, llm, announcement_id=2)

    with _tx(sessions) as session:
        judged = [s.paper_id for s in session.scalars(select(Screening).where(Screening.status == "scored"))]
        # the method is "quantum sampling": only the "quantum" paper (id 1) is above the floor; one more fills the top 2
        assert 1 in judged and len(judged) == 2


def test_search_judges_papers_and_groups_them_without_deep_analysis(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    llm = JudgingModel(_by_parity)
    with _tx(sessions) as session:
        papers = _add_papers(session, 6)
        session.add(Search(period_start="2026-01-01", period_end="2026-01-02", status="running", created_at=STAMP))
        session.flush()
        _profile(session, "quantum graph")
        screen_search(
            session,
            1,
            [p.id for p in papers],
            embedder=EMBEDDER,
            llm=llm,
            now=NOW,
            full_text=_no_text,
        )

    with _tx(sessions) as session:
        screenings = list(session.scalars(select(Screening)))
        assert {s.status for s in screenings} == {"scored"}
        assert {s.grp for s in screenings} == {"direct", "other", "none"}
        assert session.scalars(select(Job)).all() == []
        search = session.get(Search, 1)
        assert search is not None and search.status == "ready"


def test_not_relevant_marks_move_similar_paper_down(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        session.add(
            Announcement(
                announce_date="2025-12-31", category="cs.AI", status="processing", attempts=0, created_at=STAMP
            )
        )
        _add_papers(session, 1, start=0)  # "quantum"
        _add_papers(session, 1, start=1)  # "graph"
        _profile(session, "quantum graph")
        _screen(session, None)
        before = {s.paper_id: s.rank_similarity for s in session.scalars(select(Screening))}

        marked = [_add_papers(session, 1, start=start)[0] for start in range(10, 60, 10)]  # all "quantum"
        for paper in marked:
            link = session.get(AnnouncementPaper, (1, paper.id))
            assert link is not None
            link.announcement_id = 2
            session.flush()
            screening = Screening(
                paper_id=paper.id,
                announcement_id=2,
                paper_version=1,
                rank_similarity=0.0,
                status="ranked",
                created_at=STAMP,
                updated_at=STAMP,
            )
            session.add(screening)
            session.flush()
            session.add(
                Feedback(
                    screening_id=screening.id, paper_id=paper.id, mark="not_relevant", created_at="2025-12-30T00:00:00Z"
                )
            )
        _screen(session, None, announcement_id=2)
        _screen(session, None)
        after = {
            s.paper_id: s.rank_similarity
            for s in session.scalars(select(Screening).where(Screening.announcement_id == 1))
        }

    quantum, graph = sorted(before)
    assert before[quantum] - after[quantum] > 0.1
    assert before[graph] - after[graph] < before[quantum] - after[quantum]


def test_marks_older_than_180_days_are_ignored(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        paper = _add_papers(session, 1)[0]
        _profile(session, "quantum")
        _screen(session, None)
        before = session.scalars(select(Screening.rank_similarity)).one()
        session.add(
            Announcement(
                announce_date="2025-12-31", category="cs.AI", status="processing", attempts=0, created_at=STAMP
            )
        )
        screening = Screening(
            paper_id=paper.id,
            announcement_id=2,
            paper_version=1,
            rank_similarity=0.0,
            status="ranked",
            created_at=STAMP,
            updated_at=STAMP,
        )
        session.add(screening)
        session.flush()
        session.add(
            Feedback(
                screening_id=screening.id, paper_id=paper.id, mark="not_relevant", created_at="2025-01-01T00:00:00Z"
            )
        )
        session.flush()
        _screen(session, None)
        after = session.scalars(select(Screening.rank_similarity).where(Screening.announcement_id == 1)).one()
    assert after == pytest.approx(before)


def test_ranking_helpers() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert feedback_adjustment([1.0, 0.0], [], [[1.0, 0.0]]) == pytest.approx(-0.15)
    assert feedback_adjustment([1.0, 0.0], [[1.0, 0.0]], []) == pytest.approx(0.15)
    assert [shown_relevance(s) for s in (0.1, 0.2, 0.5, 0.8, 0.9)] == [0, 0, 50, 100, 100]


def test_embed_profile_replaces_vectors_and_skips_deleted_claims(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    from arxiv_scrubber.adapters.store.vectors import all_vectors

    with _tx(sessions) as session:
        _profile(session, "quantum", "graph")
        session.add(Claim(text="live", source="manual", created_at=STAMP, updated_at=STAMP))
        session.add(Claim(text="gone", source="manual", created_at=STAMP, updated_at=STAMP, deleted_at=STAMP))
        session.flush()
        embed_profile(session, EMBEDDER)
        assert sorted(all_vectors(session, "vec_profile_items")) == ["claim:1", "topic:1", "topic:2"]


def test_registered_handlers_run_the_services(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    deps = Deps(arxiv=None, llm=JudgingModel(_by_parity), embedder=EMBEDDER, clock=lambda: NOW)
    with _tx(sessions) as session:
        _add_papers(session, 2)
        session.add(ProfileTopic(kind="topic", text="quantum", created_at=STAMP, updated_at=STAMP))
        job = Job(
            type="screen",
            payload='{"announcement_id":1}',
            status="running",
            attempts=1,
            max_attempts=5,
            next_run_at=STAMP,
            created_at=STAMP,
        )
        session.add(job)
        session.flush()
        HANDLERS["embed_profile"](session, job, deps)
        HANDLERS["screen"](session, job, deps)
        assert len(list(session.scalars(select(Screening)))) == 2


class _LimitedAfter(JudgingModel):
    """A judging model whose provider limit is reached after a number of successful calls."""

    def __init__(self, successes: int, error: Exception) -> None:
        super().__init__(lambda _: _answer("unrelated", 5, 5))
        self._successes, self._error = successes, error

    def complete_json(self, **options: Any) -> tuple[Any, Usage]:
        if len(self.calls) >= self._successes:
            raise self._error
        return super().complete_json(**options)


def _screen_job(session: Session, payload: str = '{"announcement_id":1}') -> Job:
    job = Job(
        type="screen",
        payload=payload,
        status="running",
        attempts=1,
        max_attempts=5,
        next_run_at=STAMP,
        created_at=STAMP,
    )
    session.add(job)
    session.flush()
    return job


class _SubscriptionRunner:
    def __init__(self, error: RunnerError) -> None:
        self.error = error
        self.calls = 0

    def run(self, **_: object) -> str:
        self.calls += 1
        raise self.error


def _bind_subscription_judging(session: Session) -> None:
    connection = AIConnection(
        kind="cli",
        preset="codex_chatgpt",
        label="ChatGPT subscription",
        base_url=None,
        api_key=None,
        cost_class="subscription",
        status="working",
        last_error=None,
        tested_at=STAMP,
        created_at=STAMP,
    )
    session.add(connection)
    session.flush()
    session.add(RoleBinding(role="judging", connection_id=connection.id, model="gpt-5.6-terra", evaluated=0))
    session.flush()


@pytest.mark.parametrize(
    ("error", "reason"), [(LimitReached("quota"), "limit_reached"), (SignInExpired(), "signed_out")]
)
def test_digest_pauses_at_a_provider_limit_and_keeps_finished_work(
    tmp_path: Path, error: Exception, reason: str
) -> None:
    sessions = _sessions(tmp_path)
    limited = _LimitedAfter(1, error)
    deps = Deps(arxiv=None, llm=limited, embedder=EMBEDDER, clock=lambda: NOW)
    with _tx(sessions) as session:
        _add_papers(session, 12)
        _profile(session, "quantum graph")
        job = _screen_job(session)
        with pytest.raises(JobPaused):
            HANDLERS["screen"](session, job, deps)
        assert (job.status, job.paused_reason, job.attempts) == ("queued", reason, 0)
        assert job.next_run_at == "2026-01-03T05:30:00Z"
        announcement = session.get(Announcement, 1)
        assert announcement is not None and announcement.status != "ready"
        assert announcement.last_error == f"digest.paused.{reason}"

    resumed = JudgingModel(lambda _: _answer("unrelated", 5, 5))
    with _tx(sessions) as session:
        job = session.get(Job, 1)
        assert job is not None
        HANDLERS["screen"](session, job, replace(deps, llm=resumed))
    with _tx(sessions) as session:
        assert len(resumed.calls) == 1  # only the batch the limit cut off is paid for again
        assert {s.status for s in session.scalars(select(Screening))} == {"scored"}
        announcement = session.get(Announcement, 1)
        assert announcement is not None and (announcement.status, announcement.last_error) == ("ready", None)


@pytest.mark.parametrize(
    ("runner_error", "reason"),
    [(RunnerError("limit"), "limit_reached"), (RunnerError("signed_out"), "signed_out")],
)
def test_cli_selected_subscription_failure_pauses_a_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner_error: RunnerError, reason: str
) -> None:
    monkeypatch.setenv("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION", "1")
    sessions = _sessions(tmp_path)
    runner = _SubscriptionRunner(runner_error)
    monkeypatch.setattr("arxiv_scrubber.adapters.llm.factory.CliRunnerClient", lambda: runner)
    deps = Deps(arxiv=None, llm=None, embedder=EMBEDDER, clock=lambda: NOW)

    with _tx(sessions) as session:
        _add_papers(session, 2)
        _profile(session, "quantum graph")
        _bind_subscription_judging(session)
        job = _screen_job(session)
        with pytest.raises(JobPaused):
            HANDLERS["screen"](session, job, deps)
        assert (job.status, job.paused_reason, job.attempts) == ("queued", reason, 0)

    assert runner.calls == 1


def test_digest_without_a_working_role_pauses_for_a_connection(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    deps = Deps(arxiv=None, llm=None, embedder=EMBEDDER, clock=lambda: NOW)
    with _tx(sessions) as session:
        _add_papers(session, 2)
        job = _screen_job(session)
        with pytest.raises(JobPaused):
            HANDLERS["screen"](session, job, deps)
        assert (job.status, job.paused_reason, job.attempts) == ("queued", "model_unavailable", 0)
        announcement = session.get(Announcement, 1)
        assert announcement is not None
        assert announcement.last_error is not None and "judging" in announcement.last_error
        assert "Connections page" in announcement.last_error
        assert list(session.scalars(select(Screening))) == []
        assert list(session.scalars(select(SpendEntry))) == []


def test_search_at_a_provider_limit_ends_ready_with_the_rest_not_judged(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    deps = Deps(arxiv=None, llm=_LimitedAfter(1, LimitReached("quota")), embedder=EMBEDDER, clock=lambda: NOW)
    with _tx(sessions) as session:
        papers = _add_papers(session, 12)
        session.add(Search(period_start="2026-01-01", period_end="2026-01-02", status="running", created_at=STAMP))
        session.flush()
        _profile(session, "quantum graph")
        payload = json.dumps({"search_id": 1, "paper_ids": [p.id for p in papers]})
        HANDLERS["screen"](session, _screen_job(session, payload), deps)

    with _tx(sessions) as session:
        search = session.get(Search, 1)
        assert search is not None and (search.status, search.last_error) == ("ready", "The model limit was reached.")
        statuses = [s.status for s in session.scalars(select(Screening))]
        assert sorted(set(statuses)) == ["not_judged_limit", "scored"]  # the paid first batch is shown, the rest is not
        assert statuses.count("scored") == JUDGE_BATCH_SIZE


@pytest.mark.parametrize("runner_error", [RunnerError("limit"), RunnerError("signed_out")])
def test_cli_selected_subscription_failure_ends_a_search_with_unjudged_papers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner_error: RunnerError
) -> None:
    monkeypatch.setenv("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION", "1")
    sessions = _sessions(tmp_path)
    runner = _SubscriptionRunner(runner_error)
    monkeypatch.setattr("arxiv_scrubber.adapters.llm.factory.CliRunnerClient", lambda: runner)
    deps = Deps(arxiv=None, llm=None, embedder=EMBEDDER, clock=lambda: NOW)

    with _tx(sessions) as session:
        papers = _add_papers(session, 2)
        _profile(session, "quantum graph")
        _bind_subscription_judging(session)
        search = Search(period_start="2026-01-01", period_end="2026-01-02", status="running", created_at=STAMP)
        session.add(search)
        session.flush()
        payload = json.dumps({"search_id": search.id, "paper_ids": [paper.id for paper in papers]})
        HANDLERS["screen"](session, _screen_job(session, payload), deps)
        assert search.status == "ready"
        assert {row.status for row in session.scalars(select(Screening))} == {"not_judged_limit"}

    assert runner.calls == 1


def test_search_without_a_working_role_fails_naming_the_role(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    deps = Deps(arxiv=None, llm=None, embedder=EMBEDDER, clock=lambda: NOW)
    with _tx(sessions) as session:
        papers = _add_papers(session, 2)
        session.add(Search(period_start="2026-01-01", period_end="2026-01-02", status="running", created_at=STAMP))
        session.flush()
        payload = json.dumps({"search_id": 1, "paper_ids": [p.id for p in papers]})
        HANDLERS["screen"](session, _screen_job(session, payload), deps)

    with _tx(sessions) as session:
        search = session.get(Search, 1)
        assert search is not None and search.status == "failed"
        assert search.last_error is not None and "judging" in search.last_error
