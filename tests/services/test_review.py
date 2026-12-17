"""Initial-review tests: estimate, confirmation, run, limit, highlights, rerun and restart."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable, FullText, PaperMeta
from arxiv_scrubber.adapters.embed.fake import FakeEmbedder
from arxiv_scrubber.adapters.llm.client import LimitReached, SignInExpired, Usage
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import claim_next, complete
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    Claim,
    Feedback,
    Job,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Review,
    RoleBinding,
    Screening,
    Setting,
    SpendEntry,
    Verdict,
)
from arxiv_scrubber.cli_runner.client import RunnerError
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.errors import ReviewInvalid
from arxiv_scrubber.services import estimates as estimates_service
from arxiv_scrubber.services import review as review_service
from arxiv_scrubber.services.analyse import AnalysisUnavailable, analyse_paper
from arxiv_scrubber.services.budget import committed_micros
from arxiv_scrubber.services.review import (
    confirm,
    estimate_calls,
    highlights,
    rerun,
    run_estimate,
    start_estimate,
)
from arxiv_scrubber.services.screen import embed_profile
from arxiv_scrubber.web.review import ReviewProgress, _review_progress
from arxiv_scrubber.worker.registry import HANDLERS, Deps

NOW = datetime(2026, 2, 1, 6, 0, tzinfo=UTC)
STAMP = "2026-01-01T00:00:00Z"
START, END = date(2026, 1, 1), date(2026, 1, 31)
QUOTE = "sparse attention matches dense attention on every benchmark we tried"
SUPPORTING = f"Abstract. We show that {QUOTE}. Conclusion."
PLAIN = "Abstract. A study of something else entirely."
JUDGE_PRICE, ANALYSE_PRICE = 4_000, 1_500


class FakeSource:
    """arXiv with fixed per-category listings; counts default to the listing sizes."""

    def __init__(self, listings: dict[str, list[PaperMeta]], counts: dict[str, int] | None = None) -> None:
        self.listings = listings
        self.counts = counts or {}
        self.unavailable = False
        self.unavailable_texts: set[str] = set()
        self.texts: dict[str, str] = {}

    def count_period(self, category: str, start: date, end: date) -> int:
        if self.unavailable:
            raise ArxivUnavailable("down")
        return self.counts.get(category, len(self.listings.get(category, [])))

    def list_period(self, category: str, start: date, end: date) -> Iterator[PaperMeta]:
        if self.unavailable:
            raise ArxivUnavailable("down")
        yield from self.listings.get(category, [])

    def fetch_full_text(self, arxiv_id: str, version: int) -> FullText:
        if arxiv_id in self.unavailable_texts:
            raise ArxivUnavailable("down")
        return FullText(source="html", text=self.texts.get(arxiv_id, PLAIN))


class ScriptedModel:
    """Judges by title and analyses by paper text, so replies do not depend on the call order."""

    def __init__(
        self,
        judgements: dict[str, tuple[str, int, int]],
        explanation: str = "It does.",
        matched_methods: dict[str, str] | None = None,
    ) -> None:
        self.judgements = judgements
        self.matched_methods = matched_methods or {}
        self.explanation = explanation
        self.calls: list[str] = []

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        return {"judge-model": JUDGE_PRICE, "analyse-model": ANALYSE_PRICE}.get(model)

    def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[Any],
        max_tokens: int,
        repair_of: str | None = None,
    ) -> tuple[BaseModel, Usage]:
        self.calls.append(model)
        if model == "judge-model":
            papers = []
            for paper_id, title in re.findall(r"id=(\d+)\nTitle: (.*)", user):
                relation, topic, method = self.judgements.get(title, ("unrelated", 0, 0))
                papers.append(
                    {
                        "id": int(paper_id),
                        "topic": topic,
                        "method": method,
                        "relation": relation,
                        "reason": "r",
                        "needs_full_text": False,
                        "matched_method": self.matched_methods.get(title),
                    }
                )
            return schema.model_validate({"papers": papers}), Usage(1, 1, JUDGE_PRICE)
        verdicts = []
        for claim_id in re.findall(r"claim_id=(\d+):", user):
            if QUOTE in user:
                verdicts.append(self._verdict(claim_id, "supports", QUOTE))
            elif "Contradicting" in user:
                verdicts.append(self._verdict(claim_id, "contradicts", "a sentence that is not in the paper"))
            else:
                verdicts.append(self._verdict(claim_id, "unrelated", None))
        return schema.model_validate({"verdicts": verdicts}), Usage(1, 1, ANALYSE_PRICE)

    def _verdict(self, claim_id: str, verdict: str, quote: str | None) -> dict[str, object]:
        return {"claim_id": int(claim_id), "verdict": verdict, "quote": quote, "explanation": self.explanation}


def _meta(number: int, category: str, title: str | None = None) -> PaperMeta:
    return PaperMeta(
        arxiv_id=f"2601.{number:05d}",
        version=1,
        title=title or f"title {number}",
        abstract=f"abstract {number}",
        authors=[],
        categories=[category],
        submitted_at=datetime(2026, 1, 10, tzinfo=UTC),
    )


def _sessions(tmp_path: Path, *, key: bool = True, topics: bool = True, methods: bool = True) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=1_000_000,
                provider_base_url="https://provider.example/v1" if key else None,
                provider_api_key="secret" if key else None,
                model_screen="judge-model",
                model_analyse="analyse-model",
                top_n=40,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=1,
                updated_at=STAMP,
            )
        )
        session.add(ProfileCategory(category="cs.LG", created_at=STAMP))
        session.add(ProfileMethodCategory(category="stat.ME", created_at=STAMP))
        if topics:
            session.add(ProfileTopic(kind="topic", text="sparse attention", created_at=STAMP, updated_at=STAMP))
        if methods:
            session.add(ProfileTopic(kind="method", text="low-rank adaptation", created_at=STAMP, updated_at=STAMP))
        session.add(Claim(text="sparse attention matches dense", source="manual", created_at=STAMP, updated_at=STAMP))
    with sessions.begin() as session:
        embed_profile(session, FakeEmbedder())
    return sessions


def _deps(source: FakeSource, model: ScriptedModel) -> Deps:
    return Deps(arxiv=source, llm=model, embedder=FakeEmbedder(), clock=lambda: NOW)


class _SubscriptionRunner:
    def __init__(self, error: RunnerError) -> None:
        self.error = error
        self.calls = 0

    def run(self, **_: object) -> str:
        self.calls += 1
        raise self.error


def _bind_subscription_roles(session: Session) -> None:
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
    for role in ("reading", "judging", "judging_analysis"):
        session.add(RoleBinding(role=role, connection_id=connection.id, model="gpt-5.6-terra", evaluated=0))
    session.flush()


def _work(sessions: sessionmaker[Session], deps: Deps) -> int:
    """Run queued jobs like the worker does, until none is due."""
    ran = 0
    while True:
        with sessions.begin() as session:
            job = claim_next(session, NOW)
        if job is None:
            return ran
        with sessions() as session:
            active = session.merge(job)
            HANDLERS[active.type](session, active, deps)
            complete(session, active)
            session.commit()
        ran += 1


def _review(sessions: sessionmaker[Session], deps: Deps, limit: str = "5.00") -> int:
    """Start, estimate and confirm a review of January; return its id."""
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, deps)
    with sessions.begin() as session:
        confirm(session, review_id, Decimal(limit), now=NOW)
    _work(sessions, deps)
    return review_id


def _listings(papers: int = 5, method_papers: int = 3) -> dict[str, list[PaperMeta]]:
    return {
        "cs.LG": [_meta(n, "cs.LG") for n in range(1, papers + 1)],
        "stat.ME": [_meta(100 + n, "stat.ME") for n in range(1, method_papers + 1)],
    }


def test_start_refuses_without_a_provider_key(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, key=False)
    with sessions.begin() as session, pytest.raises(ReviewInvalid, match="provider"):
        start_estimate(session, START, END, now=NOW)
    with sessions() as session:
        assert session.scalar(select(func.count()).select_from(Review)) == 0


def test_start_refuses_a_profile_without_topic_and_method(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, topics=False, methods=False)
    with sessions.begin() as session, pytest.raises(ReviewInvalid) as error:
        start_estimate(session, START, END, now=NOW)
    assert error.value.message.code == "review.interest_required"


def test_start_refuses_while_another_review_is_in_progress(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        start_estimate(session, START, END, now=NOW)
    with sessions.begin() as session, pytest.raises(ReviewInvalid) as error:
        start_estimate(session, START, END, now=NOW)
    assert error.value.message.code == "review.active"


def test_estimate_counts_papers_and_caps_method_categories(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = FakeSource(_listings(), counts={"cs.LG": 5, "stat.ME": 450})
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(source, ScriptedModel({})))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        # 5 + min(450, 300) papers; 305 × 400 for judging plus ceil(5% × 305) = 16 analyses × 10 000
        assert (review.status, review.estimate_papers) == ("awaiting_confirmation", 305)
        assert (review.estimate_low_micros, review.estimate_high_micros) == (225_600, 366_600)


def test_estimate_uses_the_settled_costs_of_earlier_calls(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        for stage, cost in (("judge", 1_600), ("judge", 2_400), ("analyse", 3_000)):
            session.add(
                SpendEntry(
                    day="2026-01-05",
                    stage=stage,
                    model="m",
                    reserved_micros=cost,
                    actual_micros=cost,
                    status="settled",
                    created_at=STAMP,
                )
            )
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings(5, 0), counts={"cs.LG": 80, "stat.ME": 0}), ScriptedModel({})))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        # a judge call covers 8 papers: mean 2 000 / 8 = 250 per paper; 80 × 250 + 4 × 3 000 = 32 000
        assert (review.estimate_low_micros, review.estimate_high_micros) == (25_600, 41_600)


def test_estimate_counts_two_analyse_entries_per_paper_when_split(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.model_extract = "extract-model"
        for stage, cost in (("judge", 1_600), ("judge", 2_400), ("analyse", 3_000), ("analyse", 3_000)):
            session.add(
                SpendEntry(
                    day="2026-01-05",
                    stage=stage,
                    model="m",
                    reserved_micros=cost,
                    actual_micros=cost,
                    status="settled",
                    created_at=STAMP,
                )
            )
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings(5, 0), counts={"cs.LG": 80, "stat.ME": 0}), ScriptedModel({})))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        # 80 × 250 + 4 × (2 × 3 000) = 44 000
        assert (review.estimate_low_micros, review.estimate_high_micros) == (35_200, 57_200)


def test_estimate_waits_for_arxiv_and_fails_after_the_last_attempt(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = FakeSource(_listings())
    source.unavailable = True
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
        job = session.scalar(select(Job))
        assert job is not None
        job.attempts = 1
    deps = _deps(source, ScriptedModel({}))

    with sessions() as session, pytest.raises(ArxivUnavailable):
        job = session.scalar(select(Job))
        assert job is not None
        HANDLERS["review_estimate"](session, job, deps)
    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        assert (review.status, review.last_error) == ("estimating", "Waiting for arXiv.")

    with sessions() as session:
        job = session.scalar(select(Job))
        assert job is not None
        job.attempts = job.max_attempts
        session.commit()
        HANDLERS["review_estimate"](session, job, deps)
        session.commit()
    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        assert review.status == "failed"


def test_confirm_needs_a_valid_limit_and_stores_it(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    deps = _deps(FakeSource(_listings()), ScriptedModel({}))
    _work(sessions, deps)

    for bad in (None, Decimal("0"), Decimal("1.234")):
        with sessions.begin() as session, pytest.raises(ReviewInvalid):
            confirm(session, review_id, bad, now=NOW)
    with sessions.begin() as session:
        review = confirm(session, review_id, Decimal("2.50"), now=NOW)
        assert (review.status, review.limit_micros) == ("running", 2_500_000)
        assert review.profile_fingerprint
        run_action = session.scalars(select(Action).where(Action.kind == "initial_review").order_by(Action.id)).all()[
            -1
        ]
        assert run_action.unit_count == review.estimate_papers and run_action.unit_count
        payload = json.loads(session.scalars(select(Job.payload).where(Job.type == "review_run")).one())
        assert payload["categories"] == ["cs.LG", "stat.ME"]
    with sessions.begin() as session, pytest.raises(ReviewInvalid):
        confirm(session, review_id, Decimal("2.50"), now=NOW)


def test_method_categories_are_left_out_when_the_profile_has_no_methods(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, methods=False)
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings(), counts={"cs.LG": 5, "stat.ME": 450}), ScriptedModel({})))
    with sessions.begin() as session:
        confirm(session, review_id, Decimal("1.00"), now=NOW)
        payload = json.loads(session.scalars(select(Job.payload).where(Job.type == "review_run")).one())
        assert payload["categories"] == ["cs.LG"]
        assert session.get(Review, review_id).estimate_papers == 5  # type: ignore[union-attr]


def test_full_run_places_analyses_and_highlights_within_the_review_scope(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    listings = _listings()
    listings["cs.LG"][0] = _meta(1, "cs.LG", "direct supporting")
    listings["cs.LG"][1] = _meta(2, "cs.LG", "direct contradicting")
    listings["stat.ME"][0] = _meta(101, "stat.ME", "method study")
    source = FakeSource(listings)
    source.texts = {
        "2601.00001": SUPPORTING,
        "2601.00002": "Abstract. Contradicting text with no usable quote.",
        "2601.00101": SUPPORTING,
    }
    model = ScriptedModel(
        {
            "direct supporting": ("same_problem", 90, 10),
            "direct contradicting": ("same_problem", 80, 10),
            "method study": ("studies_method", 20, 85),
        },
        explanation="x" * 600,
    )
    deps = _deps(source, model)

    review_id = _review(sessions, deps)

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        assert review.status == "done"
        rows = {s.paper_id: s for s in session.scalars(select(Screening).where(Screening.review_id == review_id))}
        assert len(rows) == 8
        groups = sorted((s.grp, s.status) for s in rows.values())
        assert groups.count(("direct", "analysed")) == 2
        assert groups.count(("other", "analysed")) == 1
        assert groups.count(("none", "scored")) == 5
        entries = list(session.scalars(select(SpendEntry)))
        assert entries and {e.review_id for e in entries} == {review_id}
        assert committed_micros(session, NOW.date().isoformat()) == 0
        assert committed_micros(session, "", review_id=review_id) <= (review.limit_micros or 0)
        # AC-13: the contradicting verdict quoted nothing the paper says, so it is unclear and not highlighted
        verdicts = {v.paper_version_id: v for v in session.scalars(select(Verdict))}
        assert sorted(v.verdict for v in verdicts.values()) == ["supports", "supports", "unclear"]
        assert all(len(v.explanation or "") == 600 for v in verdicts.values())  # review explanations may be 800 long
        found = highlights(session, review_id)
        assert [(h.verdict.value, h.quote, h.claim_text) for h in found] == [
            ("supports", QUOTE, "sparse attention matches dense"),
            ("supports", QUOTE, "sparse attention matches dense"),
        ]
        assert [session.get(Screening, h.screening_id).grp for h in found] == ["direct", "other"]  # type: ignore[union-attr]


def test_review_retries_unavailable_full_text_and_analyses_it_later(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    listings = _listings(1, 0)
    listings["cs.LG"][0] = _meta(1, "cs.LG", "direct supporting")
    unavailable = FakeSource(listings)
    unavailable.unavailable_texts.add("2601.00001")
    model = ScriptedModel({"direct supporting": ("same_problem", 90, 10)})

    with pytest.raises(AnalysisUnavailable):
        _review(sessions, _deps(unavailable, model))

    with sessions() as session:
        row = session.scalars(select(Screening)).one()
        job = session.scalar(select(Job).where(Job.type == "review_run", Job.status == "running"))
        assert row.status == "analysis_queued"
        assert job is not None

    working = FakeSource(listings)
    working.texts["2601.00001"] = SUPPORTING
    with sessions() as session:
        job = session.scalar(select(Job).where(Job.type == "review_run", Job.status == "running"))
        assert job is not None
        job.attempts += 1
        HANDLERS["review_run"](session, job, _deps(working, model))
        complete(session, job)
        session.commit()
    _work(sessions, _deps(working, model))

    with sessions() as session:
        assert session.scalars(select(Screening)).one().status == "analysed"


def test_review_marks_unavailable_full_text_failed_on_its_last_attempt(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    listings = _listings(1, 0)
    listings["cs.LG"][0] = _meta(1, "cs.LG", "direct supporting")
    unavailable = FakeSource(listings)
    unavailable.unavailable_texts.add("2601.00001")
    model = ScriptedModel({"direct supporting": ("same_problem", 90, 10)})

    with pytest.raises(AnalysisUnavailable):
        _review(sessions, _deps(unavailable, model))

    with sessions() as session:
        job = session.scalar(select(Job).where(Job.type == "review_run", Job.status == "running"))
        assert job is not None
        job.attempts = job.max_attempts
        HANDLERS["review_run"](session, job, _deps(unavailable, model))
        session.commit()

    with sessions() as session:
        assert session.scalars(select(Screening)).one().status == "analysis_failed"


def test_limit_reached_marks_unjudged_and_unanalysed_papers_and_never_overspends(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    listings = {"cs.LG": [_meta(n, "cs.LG", f"direct {n}") for n in range(1, 25)], "stat.ME": []}
    source = FakeSource(listings)
    source.texts = {f"2601.{n:05d}": SUPPORTING for n in range(1, 25)}
    model = ScriptedModel({f"direct {n}": ("same_problem", 90, 10) for n in range(1, 25)})
    deps = _deps(source, model)

    review_id = _review(sessions, deps, limit="0.01")  # 10 000 micros: two judge calls and one analysis

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        assert review.status == "limit_reached"
        statuses = [s.status for s in session.scalars(select(Screening).order_by(Screening.id))]
        assert statuses.count("not_judged_limit") == 8
        assert statuses.count("analysed") == 1
        assert statuses.count("not_analysed_limit") == 15
        assert committed_micros(session, "", review_id=review_id) <= 10_000
        assert committed_micros(session, NOW.date().isoformat()) == 0


def test_rerun_reuses_judgements_verdicts_and_feedback_without_new_spend(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    listings = _listings(3, 0)
    listings["cs.LG"][0] = _meta(1, "cs.LG", "direct supporting")
    source = FakeSource(listings)
    source.texts = {"2601.00001": SUPPORTING}
    model = ScriptedModel({"direct supporting": ("same_problem", 90, 10)})
    deps = _deps(source, model)
    first = _review(sessions, deps)
    with sessions.begin() as session:
        marked = session.scalars(select(Screening).where(Screening.review_id == first, Screening.grp == "direct")).one()
        session.add(
            Feedback(
                screening_id=marked.id, verdict_id=None, paper_id=marked.paper_id, mark="relevant", created_at=STAMP
            )
        )
        paid = (len(model.calls), session.scalar(select(func.count()).select_from(SpendEntry)))

    with sessions.begin() as session:
        second_review = rerun(session, first, now=NOW)
        second = second_review.id
    _work(sessions, deps)
    with sessions() as session:
        review = session.get(Review, second)
        assert review is not None
        # AC-18: everything is cached, so the estimate is nothing
        assert (review.status, review.estimate_low_micros, review.estimate_high_micros) == (
            "awaiting_confirmation",
            0,
            0,
        )
    with sessions.begin() as session:
        confirm(session, second, Decimal("1.00"), now=NOW)
    _work(sessions, deps)

    with sessions() as session:
        assert session.get(Review, second).status == "done"  # type: ignore[union-attr]
        assert (len(model.calls), session.scalar(select(func.count()).select_from(SpendEntry))) == paid
        copied = session.scalars(
            select(Feedback).join(Screening, Screening.id == Feedback.screening_id).where(Screening.review_id == second)
        ).all()
        assert [(f.mark, f.paper_id) for f in copied] == [("relevant", 1)]
        assert [h.paper_id for h in highlights(session, second)] == [1]


def test_restarting_a_judging_step_does_not_charge_again(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = FakeSource(_listings(5, 0))
    model = ScriptedModel({f"title {n}": ("same_problem", 10, 10) for n in range(1, 6)})
    deps = _deps(source, model)
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, deps)
    with sessions.begin() as session:
        confirm(session, review_id, Decimal("1.00"), now=NOW)
    # list both categories, then judge once; stop before the judged state is committed
    for _ in range(3):
        with sessions() as session:
            job = claim_next(session, NOW)
            assert job is not None
            HANDLERS[job.type](session, job, deps)
            complete(session, job)
            session.commit()
    judge_calls = len(model.calls)
    assert judge_calls == 1
    with sessions.begin() as session:  # the crash lost the screenings' judged state, not the paid judgements
        for screening in session.scalars(select(Screening)):
            screening.status, screening.grp = "ranked", None

    _work(sessions, deps)

    with sessions() as session:
        assert len(model.calls) == judge_calls
        assert session.scalar(select(func.count()).select_from(SpendEntry)) == 1
        assert session.get(Review, review_id).status == "done"  # type: ignore[union-attr]


def test_a_stale_state_is_not_run_again(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    with sessions.begin() as session:
        review_service.run_review(
            session,
            review_id,
            ["cs.LG"],
            0,
            source=FakeSource(_listings()),  # type: ignore[arg-type]
            llm=None,
            embedder=FakeEmbedder(),
            now=NOW,
        )
        assert session.scalar(select(func.count()).select_from(Screening)) == 0
        assert session.scalar(select(func.count()).select_from(Job).where(Job.type == "review_run")) == 0
    with sessions.begin() as session:
        run_estimate(session, review_id, source=FakeSource(_listings()), now=NOW)  # type: ignore[arg-type]
        run_estimate(session, review_id, source=FakeSource(_listings()), now=NOW)  # type: ignore[arg-type]


def test_a_review_stores_the_matched_profile_method_on_its_screening(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = FakeSource({"cs.LG": [_meta(1, "cs.LG", "lora study"), _meta(2, "cs.LG", "other study")], "stat.ME": []})
    model = ScriptedModel(
        {"lora study": ("studies_method", 20, 85), "other study": ("studies_method", 20, 85)},
        matched_methods={"lora study": "  Low-Rank ADAPTATION ", "other study": "quantum gravity"},
    )

    review_id = _review(sessions, _deps(source, model))

    with sessions() as session:
        rows = session.scalars(select(Screening).where(Screening.review_id == review_id).order_by(Screening.id)).all()
        assert [row.matched_method for row in rows] == ["low-rank adaptation", None]


def test_a_review_reusing_a_stored_judgement_copies_its_matched_method_to_the_screening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = _sessions(tmp_path)
    source = FakeSource({"cs.LG": [], "stat.ME": [_meta(n, "stat.ME", f"old {n}") for n in range(1, 4)]})
    model = ScriptedModel(
        {f"old {n}": ("studies_method", 20, 85) for n in range(1, 4)},
        matched_methods={f"old {n}": "low-rank adaptation" for n in range(1, 4)},
    )
    first = _review(sessions, _deps(source, model))
    monkeypatch.setattr(review_service, "JUDGE_CHUNK", 8)
    source.listings["cs.LG"] = [_meta(n, "cs.LG", f"new {n}") for n in range(10, 34)]

    second = _rerun_confirmed(sessions, _deps(source, model), first, "0.01")

    with sessions() as session:
        rows = session.scalars(select(Screening).where(Screening.review_id == second).order_by(Screening.id)).all()
        assert session.get(Review, second).status == "limit_reached"  # type: ignore[union-attr]
        assert any(row.status == "not_judged_limit" for row in rows)
        reused = [row for row in rows if row.paper_id <= 3]
        assert [row.matched_method for row in reused] == ["low-rank adaptation"] * 3
        assert all(row.matched_method is None for row in rows if row.paper_id > 3)


def _rerun_confirmed(sessions: sessionmaker[Session], deps: Deps, first: int, limit: str) -> int:
    with sessions.begin() as session:
        second = rerun(session, first, now=NOW).id
    _work(sessions, deps)
    with sessions.begin() as session:
        confirm(session, second, Decimal(limit), now=NOW)
    _work(sessions, deps)
    return second


def _old_papers_reviewed(tmp_path: Path) -> tuple[sessionmaker[Session], FakeSource, ScriptedModel, int]:
    """A finished review of three direct papers whose judgements and verdicts are stored."""
    sessions = _sessions(tmp_path)
    source = FakeSource({"cs.LG": [], "stat.ME": [_meta(n, "stat.ME", f"old {n}") for n in range(1, 4)]})
    source.texts = {f"2601.{n:05d}": SUPPORTING for n in range(1, 4)}
    model = ScriptedModel({f"old {n}": ("same_problem", 90, 10) for n in range(1, 4)})
    return sessions, source, model, _review(sessions, _deps(source, model))


def test_papers_with_stored_judgements_survive_the_limit_while_judging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions, source, model, first = _old_papers_reviewed(tmp_path)
    monkeypatch.setattr(review_service, "JUDGE_CHUNK", 8)
    new = [_meta(n, "cs.LG", f"new {n}") for n in range(10, 34)]
    source.listings["cs.LG"] = new  # subscribed categories are listed before method ones, so the old papers come last

    second = _rerun_confirmed(sessions, _deps(source, model), first, "0.01")

    with sessions() as session:
        rows = session.scalars(select(Screening).where(Screening.review_id == second).order_by(Screening.id)).all()
        assert session.get(Review, second).status == "limit_reached"  # type: ignore[union-attr]
        assert [row.status for row in rows if row.paper_id <= 3] == ["analysed"] * 3
        assert any(row.status == "not_judged_limit" for row in rows)


def test_papers_with_stored_verdicts_survive_the_limit_while_analysing(tmp_path: Path) -> None:
    sessions, source, model, first = _old_papers_reviewed(tmp_path)
    new = [_meta(n, "cs.LG", f"new {n}") for n in range(10, 15)]
    source.listings["cs.LG"] = new
    source.texts.update({meta.arxiv_id: SUPPORTING for meta in new})
    model.judgements.update({f"new {n}": ("same_problem", 95, 10) for n in range(10, 15)})  # analysed before the old

    second = _rerun_confirmed(sessions, _deps(source, model), first, "0.01")

    with sessions() as session:
        rows = session.scalars(select(Screening).where(Screening.review_id == second).order_by(Screening.id)).all()
        assert session.get(Review, second).status == "limit_reached"  # type: ignore[union-attr]
        assert [row.status for row in rows if row.paper_id <= 3] == ["analysed"] * 3
        assert any(row.status == "not_analysed_limit" for row in rows)


def test_a_provider_limit_while_judging_leaves_papers_with_stored_verdicts_unmarked(tmp_path: Path) -> None:
    sessions, source, model, first = _old_papers_reviewed(tmp_path)
    source.listings["cs.LG"] = [_meta(n, "cs.LG", f"new {n}") for n in range(10, 15)]
    limited = _LimitedModel(model.judgements, model="judge-model", allowed=0, error=LimitReached("quota"))

    second = _rerun_confirmed(sessions, _deps(source, limited), first, "0.01")

    with sessions() as session:
        assert session.get(Review, second).status == "limit_reached"  # type: ignore[union-attr]
        rows = session.scalars(select(Screening).where(Screening.review_id == second).order_by(Screening.id)).all()
        assert [row.status for row in rows if row.paper_id <= 3] == ["scored"] * 3  # reusable, not "not analysed"
        assert {row.status for row in rows if row.paper_id > 3} == {"not_judged_limit"}


def test_a_cross_listed_paper_is_counted_and_reused_once_per_category(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    cross = replace(_meta(1, "cs.LG"), categories=["cs.LG", "stat.ME"])
    source = FakeSource({"cs.LG": [cross], "stat.ME": [cross]})
    deps = _deps(source, ScriptedModel({}))
    first = _review(sessions, deps)

    with sessions.begin() as session:
        second = rerun(session, first, now=NOW).id
    _work(sessions, deps)

    with sessions() as session:
        review = session.get(Review, second)
        assert review is not None
        assert (review.status, review.estimate_low_micros, review.estimate_high_micros) == (
            "awaiting_confirmation",
            0,
            0,
        )


def test_feedback_is_copied_only_for_the_same_paper_version(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = FakeSource({"cs.LG": [_meta(1, "cs.LG"), _meta(2, "cs.LG")], "stat.ME": []})
    deps = _deps(source, ScriptedModel({}))
    first = _review(sessions, deps)
    with sessions.begin() as session:
        for screening in session.scalars(select(Screening).where(Screening.review_id == first)):
            session.add(
                Feedback(
                    screening_id=screening.id,
                    verdict_id=None,
                    paper_id=screening.paper_id,
                    mark="relevant",
                    created_at=STAMP,
                )
            )
    source.listings["cs.LG"][0] = replace(_meta(1, "cs.LG"), version=2)  # paper 1 has a new version

    second = _rerun_confirmed(sessions, deps, first, "5.00")

    with sessions() as session:
        copied = session.scalars(
            select(Feedback).join(Screening, Screening.id == Feedback.screening_id).where(Screening.review_id == second)
        ).all()
        assert [f.paper_id for f in copied] == [2]


def test_a_second_review_cannot_start_while_one_awaits_confirmation(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings()), ScriptedModel({})))

    with sessions.begin() as session, pytest.raises(ReviewInvalid) as error:
        start_estimate(session, START, END, now=NOW)
    assert error.value.message.code == "review.active"
    with sessions.begin() as session:
        assert confirm(session, review_id, Decimal("1.00"), now=NOW).status == "running"


class _LimitedModel(ScriptedModel):
    """Raises a provider error for one model once it has answered a number of calls."""

    def __init__(self, judgements: dict[str, tuple[str, int, int]], *, model: str, allowed: int, error: Exception):
        super().__init__(judgements)
        self._model, self._allowed, self._error = model, allowed, error

    def complete_json(self, **options: Any) -> tuple[BaseModel, Usage]:
        if options["model"] == self._model and self.calls.count(self._model) >= self._allowed:
            raise self._error
        return super().complete_json(**options)


def _direct_papers(count: int) -> tuple[FakeSource, dict[str, tuple[str, int, int]]]:
    source = FakeSource({"cs.LG": [_meta(n, "cs.LG", f"direct {n}") for n in range(1, count + 1)], "stat.ME": []})
    source.texts = {f"2601.{n:05d}": SUPPORTING for n in range(1, count + 1)}
    return source, {f"direct {n}": ("same_problem", 90, 10) for n in range(1, count + 1)}


@pytest.mark.parametrize("error", [LimitReached("quota"), SignInExpired()])
def test_provider_limit_while_analysing_ends_the_review_not_analysed_without_failures(
    tmp_path: Path, error: Exception
) -> None:
    sessions = _sessions(tmp_path)
    source, judgements = _direct_papers(5)
    model = _LimitedModel(judgements, model="analyse-model", allowed=1, error=error)

    review_id = _review(sessions, _deps(source, model))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None and review.status == "limit_reached" and review.last_error
        statuses = [s.status for s in session.scalars(select(Screening).order_by(Screening.id))]
        assert statuses.count("analysed") == 1
        assert statuses.count("not_analysed_limit") == 4
        assert "analysis_failed" not in statuses


def test_provider_limit_while_judging_keeps_judged_papers_and_marks_the_rest_not_judged(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source, judgements = _direct_papers(24)
    model = _LimitedModel(judgements, model="judge-model", allowed=1, error=LimitReached("quota"))

    review_id = _review(sessions, _deps(source, model))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None and review.status == "limit_reached"
        rows = session.scalars(select(Screening).where(Screening.review_id == review_id)).all()
        judged = [row for row in rows if row.topic_score is not None]
        assert len(judged) == 8
        assert {row.status for row in judged} == {"not_analysed_limit"}  # judged and placed, not yet analysed
        assert [row.status for row in rows if row.topic_score is None] == ["not_judged_limit"] * 16
        assert committed_micros(session, "", review_id=review_id) == JUDGE_PRICE


@pytest.mark.parametrize("runner_error", [RunnerError("limit"), RunnerError("signed_out")])
def test_cli_selected_subscription_failure_ends_an_initial_review_with_unjudged_papers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner_error: RunnerError
) -> None:
    monkeypatch.setenv("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION", "1")
    sessions = _sessions(tmp_path)
    runner = _SubscriptionRunner(runner_error)
    monkeypatch.setattr("arxiv_scrubber.adapters.llm.factory.CliRunnerClient", lambda: runner)
    with sessions.begin() as session:
        _bind_subscription_roles(session)

    deps = Deps(arxiv=FakeSource(_listings()), llm=None, embedder=FakeEmbedder(), clock=lambda: NOW)
    review_id = _review(sessions, deps)

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None and review.status == "limit_reached"
        assert {row.status for row in session.scalars(select(Screening).where(Screening.review_id == review_id))} == {
            "not_judged_limit"
        }
    assert runner.calls == 1


def test_analysis_without_a_working_role_stops_the_run_naming_the_role(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source, judgements = _direct_papers(1)
    _review(sessions, _deps(source, ScriptedModel(judgements)))

    with sessions() as session, pytest.raises(AnalysisUnavailable, match="judging") as raised:
        analyse_paper(session, 1, screening_id=None, arxiv=source, llm=None, now=NOW)

    assert raised.value.pause_reason == "model_unavailable" and not raised.value.retryable


def _bind(session: Session, role: str, connection_id: int, cost_class: str, *, model: str = "m") -> None:
    session.add(
        AIConnection(
            id=connection_id,
            kind="api",
            preset="openai",
            label=f"{cost_class} connection",
            base_url=None,
            api_key="key",
            cost_class=cost_class,
            status="working",
            last_error=None,
            tested_at=None,
            created_at=STAMP,
        )
    )
    session.flush()
    session.add(RoleBinding(role=role, connection_id=connection_id, model=model, evaluated=1))


def test_estimate_shows_calls_instead_of_money_for_a_subscription_bound_judging_role(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _bind(session, "reading", 3, "priced")
        _bind(session, "judging", 1, "subscription")
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings(5, 0), counts={"cs.LG": 80, "stat.ME": 0}), ScriptedModel({})))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        # judging and analysis both go through the subscription: no money, 80 papers in 10 judge calls, 4 analyses
        assert (review.estimate_low_micros, review.estimate_high_micros) == (0, 0)
        assert [(c.work, c.connection, c.calls) for c in estimate_calls(session, review)] == [
            ("judging", "subscription connection", 10),
            ("analysis", "subscription connection", 4),
        ]


def test_estimate_keeps_the_money_part_for_priced_roles_beside_the_call_counts(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _bind(session, "reading", 3, "priced")
        _bind(session, "judging", 1, "free")
        _bind(session, "judging_analysis", 2, "priced")
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings(5, 0), counts={"cs.LG": 80, "stat.ME": 0}), ScriptedModel({})))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        # only the 4 analyses cost money: 4 × 10 000
        assert (review.estimate_low_micros, review.estimate_high_micros) == (32_000, 52_000)
        assert [(c.work, c.calls) for c in estimate_calls(session, review)] == [("judging", 10)]


def test_estimate_uses_rebound_models_not_legacy_settings_for_mixed_cost_analysis(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        # The legacy settings leave reading and analysis unsplit. The current role bindings do split them.
        _bind(session, "reading", 3, "priced", model="reader")
        _bind(session, "judging", 1, "subscription", model="decision")
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings(5, 0), counts={"cs.LG": 80, "stat.ME": 0}), ScriptedModel({})))

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None
        # The priced reader and subscription decision each handle four analyses.
        assert (review.estimate_low_micros, review.estimate_high_micros) == (16_000, 26_000)
        assert [(c.work, c.connection, c.calls) for c in estimate_calls(session, review)] == [
            ("judging", "subscription connection", 10),
            ("analysis", "subscription connection", 4),
        ]


def _bind_free_roles(session: Session) -> None:
    _bind(session, "judging", 1, "free", model="judge-model")
    _bind(session, "judging_analysis", 2, "free", model="analyse-model")
    _bind(session, "reading", 3, "free", model="analyse-model")


def test_confirm_sets_the_safety_cap_for_a_free_only_review_and_still_requires_a_limit_otherwise(
    tmp_path: Path,
) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _bind_free_roles(session)
        free_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, _deps(FakeSource(_listings(5, 0), counts={"cs.LG": 80, "stat.ME": 0}), ScriptedModel({})))

    with sessions.begin() as session:
        review = confirm(session, free_id, None, now=NOW)
        # 80 judged at 400 and 4 analysed at 10 000 micros: ceil(1.3 * 72 000) twice, up to whole cents
        assert (review.status, review.limit_micros) == ("running", 190_000)

    paid = tmp_path / "paid"
    paid.mkdir()
    paid_sessions = _sessions(paid)
    with paid_sessions.begin() as session:
        _bind(session, "judging", 1, "free", model="judge-model")
        _bind(session, "judging_analysis", 2, "priced", model="analyse-model")
        _bind(session, "reading", 3, "free", model="analyse-model")
        paid_id = start_estimate(session, START, END, now=NOW).id
    _work(paid_sessions, _deps(FakeSource(_listings(5, 0), counts={"cs.LG": 80, "stat.ME": 0}), ScriptedModel({})))
    with paid_sessions.begin() as session, pytest.raises(ReviewInvalid) as error:
        confirm(session, paid_id, None, now=NOW)
    assert error.value.message.code == "review.limit_required"


def test_free_only_review_with_the_safety_cap_stops_at_it_when_its_calls_become_priced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(estimates_service, "DEFAULT_JUDGE_MICROS", 1)
    monkeypatch.setattr(estimates_service, "DEFAULT_ANALYSE_MICROS", 1)
    sessions = _sessions(tmp_path)
    source, judgements = _direct_papers(24)
    started_as: list[tuple[str, int]] = []

    class _FreeThenPriced(ScriptedModel):
        """Reports a price for every call; notes how its ledger row looked while the call was in flight."""

        def complete_json(self, **options: Any) -> tuple[BaseModel, Usage]:
            with sessions() as session:
                row = session.scalars(select(SpendEntry).where(SpendEntry.status == "reserved")).one()
                started_as.append((row.cost_class, row.reserved_micros))
            return super().complete_json(**options)

    provider = _FreeThenPriced(judgements)
    # The worker resolves the free connection bound to each role and builds its client; the provider is the fake.
    monkeypatch.setattr("arxiv_scrubber.adapters.llm.factory.OpenAICompatibleChat", lambda *a, **k: provider)
    deps = Deps(arxiv=source, llm=None, embedder=FakeEmbedder(), clock=lambda: NOW)
    with sessions.begin() as session:
        _bind_free_roles(session)
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, deps)
    with sessions.begin() as session:
        review = confirm(session, review_id, None, now=NOW)
        assert review.limit_micros == 10_000  # the one-cent minimum
    _work(sessions, deps)

    with sessions() as session:
        review = session.get(Review, review_id)
        assert review is not None and review.status == "limit_reached"
        # ADR-0019: free calls reserve nothing, so the call that crosses the cap is the one accepted overshoot.
        committed = committed_micros(session, "", review_id=review_id)
        assert 10_000 < committed <= 10_000 + JUDGE_PRICE
        entries = session.scalars(select(SpendEntry).where(SpendEntry.review_id == review_id)).all()
        assert {entry.cost_class for entry in entries} == {"priced"}  # every call was reclassified when settled
        assert {entry.status for entry in entries} == {"settled"}
        # two judge calls fit under the cap, the third crosses it, and no analysis starts afterwards
        assert [(entry.stage, entry.actual_micros) for entry in entries] == [("judge", JUDGE_PRICE)] * 3
        assert "not_analysed_limit" in {s.status for s in session.scalars(select(Screening))}
    assert started_as and len(started_as) == len(entries)
    assert set(started_as) == {("free", 0)}  # each ledger row began free, with nothing reserved


class _PollingModel(ScriptedModel):
    """Records the review's progress each time the judge is asked, i.e. between the committed batches."""

    def __init__(self, judgements: dict[str, tuple[str, int, int]], poll: Any) -> None:
        super().__init__(judgements)
        self.poll = poll

    def complete_json(self, **options: Any) -> tuple[BaseModel, Usage]:
        if options["model"] == "judge-model":
            self.poll()
        return super().complete_json(**options)


def test_progress_is_visible_between_judging_batches_and_never_goes_down(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    source = FakeSource({"cs.LG": [_meta(n, "cs.LG", f"direct {n}") for n in range(1, 26)], "stat.ME": []})
    source.texts = {f"2601.{n:05d}": SUPPORTING for n in range(1, 4)}
    judgements = {f"direct {n}": ("same_problem" if n <= 3 else "unrelated", 90, 10) for n in range(1, 26)}
    seen: list[ReviewProgress] = []

    def poll() -> None:
        with sessions() as session:
            review = session.scalars(select(Review)).one()
            seen.append(_review_progress(session, review))

    model = _PollingModel(judgements, poll)
    deps = _deps(source, model)
    with sessions.begin() as session:
        review_id = start_estimate(session, START, END, now=NOW).id
    _work(sessions, deps)
    with sessions.begin() as session:
        confirm(session, review_id, Decimal("5.00"), now=NOW)
    while True:  # poll after every step, as the status page does
        with sessions.begin() as session:
            job = claim_next(session, NOW)
        if job is None:
            break
        with sessions() as session:
            active = session.merge(job)
            HANDLERS[active.type](session, active, deps)
            complete(session, active)
            session.commit()
        poll()

    judging = [p.done for p in seen if p.stage == "judging"]
    assert any(0 < done < 25 for done in judging if done is not None)
    assert [p.stage for p in seen][0] == "listing" and seen[-1].stage == "complete"
    assert {"listing", "judging", "analysing", "complete"} <= {p.stage for p in seen}
    percents = [p.percent for p in seen]
    assert percents == sorted(percents) and percents[-1] == 100
    assert (seen[-1].total, seen[-1].analysed) == (25, 3)
    assert model.calls.count("judge-model") == 4  # 25 papers, 8 per call, as before
