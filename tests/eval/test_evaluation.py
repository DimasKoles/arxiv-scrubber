"""Offline model-evaluation tests."""

from __future__ import annotations

import json
from pathlib import Path

from pytest import MonkeyPatch
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.embed.fake import FakeEmbedder
from arxiv_scrubber.adapters.llm.client import ModelOutputInvalid, ProviderUnavailable, Usage
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Setting, SpendEntry
from arxiv_scrubber.cli import main
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.eval.report import write_report
from arxiv_scrubber.eval.runner import evaluate
from arxiv_scrubber.eval.sample import load_sample


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=2_000_000,
                top_n=40,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=0,
                updated_at="2026-01-01T00:00:00Z",
            )
        )
    return sessions


def _sample(directory: Path) -> Path:
    directory.mkdir()
    (directory / "profile.json").write_text(
        json.dumps(
            {
                "categories": ["cs.AI"],
                "topics": ["sparse attention"],
                "claims": [{"id": 1, "text": "Sparse attention is effective."}],
                "provisional": True,
            }
        ),
        encoding="utf-8",
    )
    relevance = [
        {
            "arxiv_id": f"2601.{index:05d}",
            "title": f"Paper {index}",
            "abstract": "sparse attention works" if index < 8 else "unrelated biology",
            "label": "relevant" if index < 8 else "not_relevant",
        }
        for index in range(12)
    ]
    (directory / "relevance.jsonl").write_text("".join(json.dumps(item) + "\n" for item in relevance), encoding="utf-8")
    (directory / "paper.txt").write_text("Sparse attention works on this benchmark.", encoding="utf-8")
    (directory / "verdicts.jsonl").write_text(
        json.dumps(
            {
                "arxiv_id": "2601.00000",
                "version": 1,
                "claim_id": 1,
                "expected": "supports",
                "text_file": "paper.txt",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return directory


def test_screen_evaluation_records_eval_spend_and_selects_the_adequate_model(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    sample = load_sample(_sample(tmp_path / "sample"))
    replies = [
        ({"score": 90 if index < 8 else 10, "reason": "labelled example"}, Usage(1, 1, 10)) for index in range(12)
    ]
    model = FakeChatModel(replies, prices={"cheap": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    result = report.models[0]
    assert result.top_ten_precision == 0.8
    assert result.threshold_accuracy == 1.0
    assert result.cost_per_item_micros == 10
    assert report.cheapest_model == "cheap"
    assert report.provisional is True
    markdown, report_json = write_report(report, tmp_path / "report")
    assert "PROVISIONAL SAMPLE" in markdown.read_text(encoding="utf-8")
    assert json.loads(report_json.read_text(encoding="utf-8"))["cheapest_model_meeting_floor"] == "cheap"
    with sessions() as session:
        entries = list(session.scalars(select(SpendEntry)))
    assert len(entries) == 12
    assert {(entry.day, entry.stage) for entry in entries} == {("eval-2026-01-02", "eval")}


def test_analysis_without_labels_is_reported_without_a_model_call(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    directory = _sample(tmp_path / "sample")
    (directory / "verdicts.jsonl").write_text("", encoding="utf-8")
    sample = load_sample(directory)
    model = FakeChatModel([], prices={"cheap": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="analyse",
            llm=model,
            embedder=None,
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    assert report.not_evaluated == "not evaluated — no labels"
    assert model.calls == []


def test_evaluation_stops_and_marks_the_report_partial_at_its_dedicated_budget(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    sample = load_sample(_sample(tmp_path / "sample"))
    model = FakeChatModel([({"score": 90, "reason": "labelled example"}, Usage(1, 1, 10))], prices={"cheap": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=10,
            day="eval-2026-01-02",
            threshold=70,
        )

    assert report.partial is True
    assert report.models[0].partial is True
    assert len(model.calls) == 1


def test_invalid_screen_reply_counts_as_a_miss_and_does_not_abort_the_report(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    sample = load_sample(_sample(tmp_path / "sample"))
    invalid = ModelOutputInvalid(Usage(1, 1, 10), "not json")
    model = FakeChatModel(
        [invalid, invalid]
        + [
            ({"score": 90 if index < 8 else 10, "reason": "labelled example"}, Usage(1, 1, 10))
            for index in range(1, 12)
        ],
        prices={"cheap": 10},
    )

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    result = report.models[0]
    assert result.threshold_accuracy == 11 / 12
    assert result.top_ten_precision == 0.7
    assert result.partial is False
    assert report.cheapest_model == "cheap"


def test_all_invalid_screen_replies_cannot_meet_the_quality_floor(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    sample = load_sample(_sample(tmp_path / "sample"))
    invalid = ModelOutputInvalid(Usage(1, 1, 10), "not json")
    model = FakeChatModel([invalid] * 24, prices={"broken": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["broken"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    assert report.models[0].top_ten_precision == 0.0
    assert report.cheapest_model is None


def test_unavailable_or_unpriced_model_does_not_stop_later_models(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    sample = load_sample(_sample(tmp_path / "sample"))
    replies = [ProviderUnavailable("down", never_billed=True)] + [
        ({"score": 90 if index < 8 else 10, "reason": "labelled example"}, Usage(1, 1, 10)) for index in range(12)
    ]
    model = FakeChatModel(replies, prices={"unavailable": 10, "cheap": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["unavailable", "no-price", "cheap"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    unavailable, unpriced, cheap = report.models
    assert unavailable.partial is True and unavailable.unavailable is True
    assert unpriced.partial is True and unpriced.unavailable is True
    assert cheap.top_ten_precision == 0.8
    assert report.cheapest_model == "cheap"


def test_analysis_reports_agreement_and_uses_the_production_text_limit(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    directory = _sample(tmp_path / "sample")
    (directory / "paper.txt").write_text("evidence passage confirms sparse attention " * 4_000, encoding="utf-8")
    sample = load_sample(directory)
    model = FakeChatModel(
        [
            (
                {
                    "verdicts": [
                        {
                            "claim_id": 1,
                            "verdict": "supports",
                            "quote": "evidence passage confirms sparse attention",
                            "explanation": "The text supports the claim.",
                        }
                    ]
                },
                Usage(1, 1, 10),
            )
        ],
        prices={"cheap": 10},
    )

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="analyse",
            llm=model,
            embedder=None,
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    assert report.models[0].verdict_agreement == 1.0
    assert report.cheapest_model == "cheap"
    assert len(model.calls[0]["user"]) < 130_000


def test_analysis_reads_with_the_reader_model_before_the_decider_decides(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    directory = _sample(tmp_path / "sample")
    (directory / "paper.txt").write_text("evidence passage confirms sparse attention " * 10, encoding="utf-8")
    sample = load_sample(directory)
    usage = Usage(1, 1, 10)
    evidence = {"passages": ["evidence passage confirms sparse attention"], "claims": []}
    decision = {
        "verdicts": [
            {
                "claim_id": 1,
                "verdict": "supports",
                "quote": "evidence passage confirms sparse attention",
                "explanation": "The passage supports the claim.",
            }
        ]
    }
    model = FakeChatModel([(evidence, usage), (decision, usage)], prices={"cheap": 10, "reader": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="analyse",
            llm=model,
            embedder=None,
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
            reader_model="reader",
        )

    assert report.models[0].verdict_agreement == 1.0
    assert [call["model"] for call in model.calls] == ["reader", "cheap"]
    assert "<paper_evidence>" in str(model.calls[1]["user"])


def test_analysis_prompt_asks_for_explanations_in_the_requested_language(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    directory = _sample(tmp_path / "sample")
    (directory / "paper.txt").write_text("evidence passage confirms sparse attention " * 10, encoding="utf-8")
    reply = {
        "verdicts": [
            {
                "claim_id": 1,
                "verdict": "supports",
                "quote": "evidence passage confirms sparse attention",
                "explanation": "The passage supports the claim.",
            }
        ]
    }
    model = FakeChatModel([(reply, Usage(1, 1, 10))], prices={"cheap": 10})

    with sessions() as session:
        evaluate(
            session,
            sample=load_sample(directory),
            models=["cheap"],
            stage="analyse",
            llm=model,
            embedder=None,
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
            language="uk",
        )

    assert 'Write the "explanation" text in Ukrainian' in str(model.calls[0]["system"])


def test_each_evaluation_run_gets_its_own_budget(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    sample = load_sample(_sample(tmp_path / "sample"))
    replies = [
        ({"score": 90 if index % 12 < 8 else 10, "reason": "labelled example"}, Usage(1, 1, 10)) for index in range(24)
    ]
    model = FakeChatModel(replies, prices={"cheap": 10})

    with sessions() as session:
        first = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=120,
            day="eval-2026-01-02",
            threshold=70,
        )
        second = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=120,
            day="eval-2026-01-02",
            threshold=70,
        )

    assert first.partial is False
    assert second.partial is False
    assert len(model.calls) == 24


def test_cheapest_selection_compares_costs(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    sample = load_sample(_sample(tmp_path / "sample"))
    replies = [
        ({"score": 90 if index < 8 else 10, "reason": "labelled example"}, Usage(1, 1, 20)) for index in range(12)
    ] + [({"score": 90 if index < 8 else 10, "reason": "labelled example"}, Usage(1, 1, 10)) for index in range(12)]
    model = FakeChatModel(replies, prices={"expensive": 20, "cheap": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["expensive", "cheap"],
            stage="screen",
            llm=model,
            embedder=FakeEmbedder(),
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    assert report.cheapest_model == "cheap"


def test_eval_command_runs_a_tiny_sample_with_a_fake_model(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    sessions = _sessions(tmp_path)
    sample = _sample(tmp_path / "sample")
    model = FakeChatModel(
        [
            (
                {
                    "verdicts": [
                        {
                            "claim_id": 1,
                            "verdict": "supports",
                            "quote": "Sparse attention works",
                            "explanation": "The paper confirms the claim.",
                        }
                    ]
                },
                Usage(1, 1, 10),
            )
        ],
        prices={"cheap": 10},
    )
    monkeypatch.setattr("arxiv_scrubber.eval.command.load_config", lambda: AppConfig(data_dir=tmp_path))
    monkeypatch.setattr("arxiv_scrubber.eval.command.run_migrations", lambda _: None)
    monkeypatch.setattr("arxiv_scrubber.eval.command.make_engine", lambda _: object())
    monkeypatch.setattr("arxiv_scrubber.eval.command.session_factory", lambda _: sessions)
    monkeypatch.setattr("arxiv_scrubber.eval.command.from_settings", lambda _: model)

    assert (
        main(
            [
                "eval",
                "--sample",
                str(sample),
                "--models",
                "cheap",
                "--stage",
                "analyse",
                "--out",
                str(tmp_path / "report"),
            ]
        )
        == 0
    )
    assert (tmp_path / "report" / "evaluation.json").is_file()


def test_analysis_counts_an_unrelated_label_answered_with_supports_as_a_disagreement(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    directory = _sample(tmp_path / "sample")
    (directory / "paper.txt").write_text("evidence passage confirms sparse attention", encoding="utf-8")
    (directory / "verdicts.jsonl").write_text(
        json.dumps(
            {
                "arxiv_id": "2601.00000",
                "version": 1,
                "claim_id": 1,
                "expected": "unrelated",
                "text_file": "paper.txt",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sample = load_sample(directory)
    reply = {
        "verdicts": [
            {
                "claim_id": 1,
                "verdict": "supports",
                "quote": "evidence passage confirms sparse attention",
                "explanation": "The text supports the claim.",
            }
        ]
    }
    model = FakeChatModel([(reply, Usage(1, 1, 10))], prices={"cheap": 10})

    with sessions() as session:
        report = evaluate(
            session,
            sample=sample,
            models=["cheap"],
            stage="analyse",
            llm=model,
            embedder=None,
            budget_micros=1_000_000,
            day="eval-2026-01-02",
            threshold=70,
        )

    assert report.models[0].verdict_agreement == 0.0
