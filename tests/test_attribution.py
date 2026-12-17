"""Every start path attributes its calls and job events to an action and stores no confidential text (AC-01, AC-04)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv.recorded import RecordedArxivSource
from arxiv_scrubber.adapters.embed.fake import FakeEmbedder
from arxiv_scrubber.adapters.llm.client import Usage
from arxiv_scrubber.adapters.llm.factory import ModelSelection
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import claim_next, complete, enqueue
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    Announcement,
    AnnouncementPaper,
    CallPaper,
    Job,
    JobEvent,
    Paper,
    PaperVersion,
    ProfileCategory,
    ProfileTopic,
    Researcher,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.adapters.store.vectors import upsert_vector
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.composition import CompositionKind
from arxiv_scrubber.eval.runner import evaluate
from arxiv_scrubber.eval.sample import load_sample
from arxiv_scrubber.services import ask as ask_module
from arxiv_scrubber.services import connections
from arxiv_scrubber.services.actions import action_context, close_action, open_action
from arxiv_scrubber.services.ask import Answer, ask
from arxiv_scrubber.services.drafts import give_consent, save_upload
from arxiv_scrubber.services.imports import start_import
from arxiv_scrubber.services.review import start_estimate
from arxiv_scrubber.services.search import start_search
from arxiv_scrubber.web import papers as papers_module
from arxiv_scrubber.web import schedule as schedule_module
from arxiv_scrubber.worker.registry import HANDLERS, Deps
from arxiv_scrubber.worker.scheduler import _open_digest_actions
from tests.services.test_drafts import DRAFT_TEXT, SECRET_SENTENCE, _text_pdf

try:
    from tests.eval.test_judge_evaluation import FIXTURE_SAMPLE, _replies
except ModuleNotFoundError:  # the evaluation samples are not published
    pytest.skip("evaluation samples are not published", allow_module_level=True)

NOW = datetime(2026, 4, 2, 12, 0, tzinfo=UTC)
STAMP = "2026-01-01T00:00:00Z"
FIXTURES = Path(__file__).parent / "fixtures" / "arxiv" / "own_papers"
QUESTION = "Does the confidential widget constant of my unpublished study hold?"
KEY = "sk-attribution-key-that-must-not-leak"
CLAIM_TEXT = "The effect X vanishes below T."
QUOTE = "This abstract contains a sufficiently long verbatim passage for checking."
# T6 records composition for its own model calls; the three pipeline paths are covered here for attribution.
COMPOSITION_KINDS = {"import", "draft_extraction", "paper_question", "connection_test", "evaluation"}


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=10_000_000,
                question_limit_micros=1_000_000,
                model_extract="extract-model",
                model_screen="screen-model",
                model_analyse="analyse-model",
                provider_base_url="https://provider.example/v1",
                provider_api_key=KEY,
                top_n=2,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=1,
                updated_at=STAMP,
            )
        )
        session.add(Researcher(id=1, username="r", password_hash="x", created_at=STAMP))  # noqa: S106
        session.add(ProfileCategory(category="cs.AI", created_at=STAMP))
        session.add(ProfileTopic(kind="topic", text="quantum", created_at=STAMP, updated_at=STAMP))
        session.add(ProfileTopic(kind="method", text="monte carlo", created_at=STAMP, updated_at=STAMP))
        session.add(
            AIConnection(id=1, kind="api", preset="compatible", label="Test", status="working", created_at=STAMP)
        )
    return sessions


def _run_job(session: Session, job_type: str, deps: Deps) -> None:
    """Run a queued job the way the worker does: inside the action it belongs to."""
    job = claim_next(session, NOW)
    assert job is not None and job.type == job_type
    with action_context(job.action_id):
        HANDLERS[job_type](session, job, deps)
    complete(session, job, now=NOW)
    session.commit()


def _finish_job(session: Session, action_kind: str, job_type: str) -> None:
    """Record the worker lifecycle for a path whose model work is outside this task's fakes."""
    job = session.scalar(select(Job).join(Action).where(Action.kind == action_kind, Job.type == job_type))
    assert job is not None
    complete(session, job, now=NOW)
    session.commit()


def _import(session: Session) -> None:
    llm = FakeChatModel(
        [
            ({"topics": ["CMB lensing"], "claims": [CLAIM_TEXT]}, Usage(1, 1, 10)),
            ({"topics": ["foregrounds"], "claims": []}, Usage(1, 1, 10)),
        ],
        prices={"extract-model": 10},
    )
    start_import(session, "2401.00001 2305.12345", now=NOW)
    _run_job(
        session, "import_papers", Deps(arxiv=RecordedArxivSource(FIXTURES), llm=llm, embedder=None, clock=lambda: NOW)
    )


def _draft(session: Session, directory: Path) -> None:
    draft = save_upload(session, directory, "my-unpublished-draft.pdf", [_text_pdf()], now=NOW)
    give_consent(session, draft.id, now=NOW)
    session.commit()
    llm = FakeChatModel([({"claims": ["Claim A."], "methods": []}, Usage(1, 1, 10))], prices={"extract-model": 10})
    _run_job(session, "extract_draft", Deps(arxiv=None, llm=llm, embedder=None, clock=lambda: NOW))


def _search(session: Session) -> None:
    class Source:
        def list_period(self, category: str, start: date, end: date):  # type: ignore[no-untyped-def]
            return iter(())

    start_search(session, date(2026, 1, 1), date(2026, 4, 1), now=NOW)
    session.commit()
    _run_job(session, "search", Deps(arxiv=Source(), llm=None, embedder=FakeEmbedder(), clock=lambda: NOW))


def _review(session: Session) -> None:
    start_estimate(session, date(2026, 1, 1), date(2026, 4, 1), now=NOW)
    session.commit()


def _question(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = FakeEmbedder()
    paper = Paper(
        id=1,
        arxiv_id="2401.00001",
        latest_version=1,
        title="Paper 1",
        abstract=f"Paper 1. {QUOTE}",
        authors='["A"]',
        categories='["astro-ph"]',
        submitted_at=None,
        created_at=STAMP,
        updated_at=STAMP,
    )
    session.add(paper)
    session.flush()
    upsert_vector(session, "vec_papers", 1, embedder.embed([f"{paper.title}\n{paper.abstract}"])[0])
    llm = FakeChatModel(
        [({"papers": [{"ref": "P1", "explanation": "related", "quote": QUOTE}]}, Usage(1, 1, 10))],
        prices={"answer-model": 10},
    )
    connection = session.get(AIConnection, 1)
    assert connection is not None
    monkeypatch.setattr(ask_module, "model_for", lambda session, stage: ModelSelection(llm, "answer-model", connection))
    action = open_action(session, "paper_question", "button", unit_count=1)
    with action_context(action.id):
        assert isinstance(ask(session, embedder, QUESTION, "en"), Answer)
    close_action(session, action.id, "finished")
    session.commit()


def _connection_test(session: Session) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-5-mini"}, {"id": "gpt-6.1-terra"}]})
        body = {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }
        return httpx.Response(200, json=body)

    connection = connections.create(session, preset="openai", label="Mine", api_key=KEY, base_url=None)
    action = open_action(session, "connection_test", "button", ("connection", connection.id))
    with action_context(action.id):
        assert connections.test(session, connection.id, client=httpx.Client(transport=httpx.MockTransport(handler))).ok
    close_action(session, action.id, "finished")
    session.commit()


def _evaluation(session: Session) -> None:
    sample = load_sample(FIXTURE_SAMPLE)
    llm = FakeChatModel(_replies(sample), prices={"cheap": 12})
    action = open_action(session, "evaluation", "tool")
    with action_context(action.id):
        evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="judge",
            llm=llm,
            embedder=None,
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )
    close_action(session, action.id, "finished")
    session.commit()


def _announcement(session: Session, announce_date: str) -> Announcement:
    announcement = Announcement(
        announce_date=announce_date,
        category="cs.AI",
        source="rss",
        status="processing",
        attempts=0,
        last_error=None,
        published_at=None,
        ready_at=None,
        created_at=STAMP,
    )
    session.add(announcement)
    session.flush()
    return announcement


def _analyse_now(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    paper = Paper(
        arxiv_id="2604.00001",
        latest_version=1,
        title="Analysis paper",
        abstract="",
        authors="[]",
        categories="[]",
        submitted_at=None,
        created_at=STAMP,
        updated_at=STAMP,
    )
    session.add(paper)
    session.flush()
    session.add(PaperVersion(paper_id=paper.id, version=1, created_at=STAMP))
    session.flush()
    monkeypatch.setattr(papers_module, "render", lambda *_args, **_kwargs: None)
    papers_module.reanalyse(SimpleNamespace(headers={}), paper.id, session, confirmed="1", confirmed_upper="unknown")  # type: ignore[arg-type]
    _finish_job(session, "analyse_now", "analyse_paper")


def _run_now(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    announcement = _announcement(session, "2026-04-02")
    paper = Paper(
        arxiv_id="2604.00002",
        latest_version=1,
        title="Scheduled paper",
        abstract="",
        authors="[]",
        categories="[]",
        submitted_at=None,
        created_at=STAMP,
        updated_at=STAMP,
    )
    session.add(paper)
    session.flush()
    session.add(AnnouncementPaper(announcement_id=announcement.id, paper_id=paper.id, kind="new"))
    job = enqueue(session, "screen", {"announcement_id": announcement.id}, run_at=datetime(2030, 1, 1, tzinfo=UTC))
    assert job is not None
    session.commit()
    monkeypatch.setattr(schedule_module, "_page", lambda *_args, **_kwargs: None)
    schedule_module.schedule_run_now(SimpleNamespace(), session, confirmed="1", confirmed_upper="unknown")  # type: ignore[arg-type]
    _finish_job(session, "run_now", "screen")


def _digest_run(session: Session) -> None:
    announcement = _announcement(session, "2026-04-03")
    job = enqueue(session, "screen", {"announcement_id": announcement.id}, run_at=NOW)
    assert job is not None
    _open_digest_actions(session, NOW)
    session.commit()
    _finish_job(session, "digest_run", "screen")


def test_every_start_path_attributes_its_calls_and_events_and_stores_no_confidential_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        _import(session)
        _draft(session, tmp_path)
        _search(session)
        _review(session)
        _question(session, monkeypatch)
        _connection_test(session)
        _evaluation(session)
        _analyse_now(session, monkeypatch)
        _run_now(session, monkeypatch)
        _digest_run(session)

    with sessions() as session:
        kinds = {action.kind for action in session.scalars(select(Action))}
        assert kinds == {
            "import",
            "draft_extraction",
            "period_search",
            "initial_review",
            "paper_question",
            "connection_test",
            "evaluation",
            "analyse_now",
            "run_now",
            "digest_run",
        }
        actions = {action.id: action.kind for action in session.scalars(select(Action))}
        entries = list(session.scalars(select(SpendEntry)))
        assert {actions[entry.action_id] for entry in entries if entry.action_id is not None} >= COMPOSITION_KINDS
        assert [entry.id for entry in entries if entry.action_id is None] == []
        assert [job.id for job in session.scalars(select(Job)) if job.action_id is None] == []
        events = list(session.scalars(select(JobEvent)))
        assert events and {event.action_id for event in events} <= set(actions)

        allowed = {kind.value for kind in CompositionKind}
        for entry in entries:
            if actions[entry.action_id or 0] not in COMPOSITION_KINDS:
                continue
            assert entry.composition is not None, entry.id
            parsed = json.loads(entry.composition)
            assert parsed and all(kind in allowed and isinstance(count, int) for kind, count, _ in parsed)

        questions = [entry.id for entry in entries if actions[entry.action_id or 0] == "paper_question"]
        assert questions
        assert session.scalars(select(CallPaper).where(CallPaper.spend_entry_id.in_(questions))).all() == []

        stored = json.dumps(
            [
                [list(row) for row in session.execute(text(f"SELECT * FROM {table}"))]  # noqa: S608
                for table in ("spend_entries", "job_events", "actions")
            ],
            default=str,
        )
    sample = load_sample(FIXTURE_SAMPLE)
    confidential = [QUESTION, KEY, SECRET_SENTENCE, DRAFT_TEXT[:40], "my-unpublished-draft", CLAIM_TEXT, "CMB lensing"]
    confidential += [claim.text for claim in sample.profile.claims] + list(sample.profile.topics)
    confidential += [label.title for label in sample.relevance] + [label.abstract[:40] for label in sample.relevance]
    assert [value for value in confidential if value and value in stored] == []
