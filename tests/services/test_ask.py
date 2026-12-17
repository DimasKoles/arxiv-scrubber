"""Private paper-question service tests with local fakes only."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.embed.fake import FakeEmbedder
from arxiv_scrubber.adapters.llm.client import ProviderUnavailable, Usage
from arxiv_scrubber.adapters.llm.factory import ModelSelection
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import AIConnection, Paper, Setting, SpendEntry
from arxiv_scrubber.adapters.store.vectors import upsert_vector
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services import ask as ask_module
from arxiv_scrubber.services.ask import Answer, EmptyCorpus, Failed, InvalidQuestion, QuestionRefused, ask

STAMP = "2026-01-01T00:00:00Z"
QUOTE = "This abstract contains a sufficiently long verbatim passage for checking."


@contextmanager
def _tx(sessions: sessionmaker[Session]) -> Iterator[Session]:
    with sessions() as session:
        yield session
        session.commit()


def _sessions(tmp_path: Path, *, budget: int = 1000, question_limit: int = 1000) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=budget,
                question_limit_micros=question_limit,
                top_n=2,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=0,
                updated_at=STAMP,
            )
        )
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="compatible",
                label="Test",
                cost_class="priced",
                status="working",
                created_at=STAMP,
            )
        )
    return sessions


def _add_papers(session: Session, count: int = 1) -> None:
    embedder = FakeEmbedder()
    for number in range(1, count + 1):
        paper = Paper(
            id=number,
            arxiv_id=f"2401.{number:05d}",
            latest_version=1,
            title=f"Paper {number}",
            abstract=f"Paper {number}. {QUOTE}",
            authors='["A"]',
            categories='["astro-ph"]',
            submitted_at=None,
            created_at=STAMP,
            updated_at=STAMP,
        )
        session.add(paper)
        session.flush()
        upsert_vector(session, "vec_papers", number, embedder.embed([f"{paper.title}\n{paper.abstract}"])[0])


def _select(monkeypatch, llm: FakeChatModel) -> None:  # type: ignore[no-untyped-def]
    connection = AIConnection(
        id=1,
        kind="api",
        preset="compatible",
        label="Test",
        cost_class="priced",
        status="working",
        created_at=STAMP,
    )
    monkeypatch.setattr(ask_module, "model_for", lambda session, stage: ModelSelection(llm, "answer-model", connection))


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return super().embed(texts)


def test_invalid_and_empty_questions_do_not_call_a_model(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path)
    llm = FakeChatModel([], prices={"answer-model": 10})
    _select(monkeypatch, llm)
    with _tx(sessions) as session:
        assert isinstance(ask(session, FakeEmbedder(), "no", "en"), InvalidQuestion)
        assert isinstance(ask(session, FakeEmbedder(), "valid question", "en"), EmptyCorpus)
    assert llm.calls == []


def test_answer_filters_unknown_repeated_long_and_unverified_cards(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path)
    reply = {
        "papers": [
            {"ref": "unknown", "explanation": "x", "quote": QUOTE},
            {"ref": "P1", "explanation": "first", "quote": "too short"},
            {"ref": "P1", "explanation": "repeat", "quote": QUOTE},
        ]
    }
    llm = FakeChatModel([(reply, Usage(1, 1, 10))], prices={"answer-model": 10})
    _select(monkeypatch, llm)
    with _tx(sessions) as session:
        _add_papers(session)
        result = ask(session, FakeEmbedder(), "valid question", "en")
    assert isinstance(result, Answer)
    assert result.considered == 1 and result.cards == []
    assert "English" in str(llm.calls[0]["system"])


def test_answer_uses_at_most_thirty_papers_and_five_cards(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path, budget=10_000, question_limit=10_000)
    reply = {"papers": [{"ref": f"P{i}", "explanation": "related", "quote": QUOTE} for i in range(1, 8)]}
    llm = FakeChatModel([(reply, Usage(1, 1, 10))], prices={"answer-model": 10})
    _select(monkeypatch, llm)
    with _tx(sessions) as session:
        _add_papers(session, 31)
        result = ask(session, FakeEmbedder(), "valid question", "en")
    assert isinstance(result, Answer)
    assert result.considered == 30 and len(result.cards) == 5


def test_refusal_and_provider_failure_are_safe_results(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path, budget=5, question_limit=5)
    llm = FakeChatModel([], prices={"answer-model": 10})
    _select(monkeypatch, llm)
    with _tx(sessions) as session:
        _add_papers(session)
        refused = ask(session, FakeEmbedder(), "valid question", "en")
    assert isinstance(refused, QuestionRefused) and refused.which == "budget"

    sessions = _sessions(tmp_path / "failure")
    llm = FakeChatModel([ProviderUnavailable("down", never_billed=True)], prices={"answer-model": 10})
    _select(monkeypatch, llm)
    with _tx(sessions) as session:
        _add_papers(session)
        failed = ask(session, FakeEmbedder(), "valid question", "en")
    assert failed == Failed("ProviderUnavailable")


def test_question_text_is_not_logged(tmp_path: Path, monkeypatch, caplog) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path)
    question = "private question text not for logs"
    llm = FakeChatModel([({"papers": []}, Usage(1, 1, 10))], prices={"answer-model": 10})
    _select(monkeypatch, llm)
    caplog.set_level(logging.INFO, logger="arxiv_scrubber")
    with _tx(sessions) as session:
        _add_papers(session)
        assert isinstance(ask(session, FakeEmbedder(), question, "en"), Answer)
    assert question not in caplog.text


def test_russian_question_translates_before_retrieval_and_spends_twice(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path, budget=1_000, question_limit=1_000)
    english = "Which papers estimate surface code thresholds under correlated noise?"
    llm = FakeChatModel(
        [({"english": english}, Usage(1, 1, 10)), ({"papers": []}, Usage(1, 1, 10))], prices={"answer-model": 10}
    )
    _select(monkeypatch, llm)
    embedder = RecordingEmbedder()
    with _tx(sessions) as session:
        _add_papers(session)
        result = ask(session, embedder, "Какие статьи оценивают порог ошибок?", "ru")
        entries = list(session.scalars(select(SpendEntry).order_by(SpendEntry.id)))

    assert isinstance(result, Answer)
    assert embedder.texts == [english]
    assert len(llm.calls) == 2
    assert len(entries) == 2 and all(entry.stage == "answer" for entry in entries)
    assert "Какие статьи" in str(llm.calls[1]["user"])
    assert result.retrieval_query == english
    assert result.provenance.model == "answer-model"
    assert result.provenance.calls == 2
    assert result.provenance.input_tokens == 2
    assert result.provenance.output_tokens == 2
    assert result.provenance.cost_micros == 20


def test_translation_failure_falls_back_to_original_question(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path)
    question = "Який поріг помилок поверхневого коду?"
    llm = FakeChatModel(
        [ProviderUnavailable("down", never_billed=True), ({"papers": []}, Usage(1, 1, 10))], prices={"answer-model": 10}
    )
    _select(monkeypatch, llm)
    embedder = RecordingEmbedder()
    with _tx(sessions) as session:
        _add_papers(session)
        result = ask(session, embedder, question, "uk")

    assert isinstance(result, Answer)
    assert embedder.texts == [question]
    assert len(llm.calls) == 2


def test_english_question_skips_translation(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    sessions = _sessions(tmp_path)
    llm = FakeChatModel([({"papers": []}, Usage(1, 1, 10))], prices={"answer-model": 10})
    _select(monkeypatch, llm)
    with _tx(sessions) as session:
        _add_papers(session)
        result = ask(session, FakeEmbedder(), "Which papers estimate error thresholds?", "en")

    assert isinstance(result, Answer)
    assert len(llm.calls) == 1


class _Estimator:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        self.calls.append((prompt_chars, max_tokens))
        return prompt_chars + max_tokens


def test_question_estimate_covers_thirty_abstracts_and_the_translation_call(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with _tx(sessions) as session:
        _add_papers(session)
        english, russian = _Estimator(), _Estimator()
        plain = ask_module.estimate_question_micros(session, english, "m", "en")
        translated = ask_module.estimate_question_micros(session, russian, "m", "ru")

    assert len(english.calls) == 1 and len(russian.calls) == 2
    prompt_chars, max_tokens = english.calls[0]
    assert max_tokens == ask_module._MAX_TOKENS and prompt_chars > 30 * len(f"Paper 1. {QUOTE}")
    assert russian.calls[1][1] == ask_module._TRANSLATION_MAX_TOKENS
    assert plain is not None and translated is not None and translated > plain
