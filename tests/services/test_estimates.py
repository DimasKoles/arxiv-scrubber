"""Cost estimate service tests: history, price list, backups, unknown prices, shortfalls, scheduled runs."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.llm import client as llm_client
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    Announcement,
    AnnouncementPaper,
    Paper,
    RoleBackup,
    RoleBinding,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.adapters.store.provider_prices import save as save_provider_prices
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.services.estimates import ESTIMATE_HIGH, ESTIMATE_LOW, estimate

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
STAMP = "2026-12-17T00:00:00Z"
PAID_MODEL = "gpt-5-mini"  # openai table price: 0.25 / 2.00 USD per million tokens
OTHER_MODEL = "gpt-6.1-terra"


def _sessions(tmp_path: Path, *, budget: int = 1_000_000, question_limit: int = 200_000) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=budget,
                question_limit_micros=question_limit,
                top_n=40,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=0,
                updated_at=STAMP,
            )
        )
    return sessions


def _connection(
    session: Session, connection_id: int, preset: str, cost_class: str, label: str, base_url: str | None = None
) -> None:
    session.add(
        AIConnection(
            id=connection_id,
            kind="api",
            preset=preset,
            label=label,
            base_url=base_url,
            api_key="key",
            cost_class=cost_class,
            status="working",
            created_at=STAMP,
        )
    )
    session.flush()


def _bind(session: Session, role: str, connection_id: int, model: str) -> None:
    session.add(RoleBinding(role=role, connection_id=connection_id, model=model, evaluated=1))
    session.flush()


def _backup(session: Session, role: str, connection_id: int, model: str, *, allow_paid: bool = True) -> None:
    session.add(RoleBackup(role=role, position=1, connection_id=connection_id, model=model, allow_paid=int(allow_paid)))
    session.flush()


def _paid_roles(session: Session, model: str = PAID_MODEL) -> None:
    _connection(session, 1, "openai", "priced", "OpenAI")
    for role in ("judging", "reading", "answering"):
        _bind(session, role, 1, model)


def _past_action(
    session: Session,
    kind: str,
    cost_micros: int,
    *,
    units: int = 1,
    model: str = PAID_MODEL,
    days_ago: int = 1,
    outcome: str = "finished",
) -> None:
    finished = (NOW - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    action = Action(
        kind=kind, trigger="button", started_at=finished, finished_at=finished, outcome=outcome, unit_count=units
    )
    session.add(action)
    session.flush()
    session.add(
        SpendEntry(
            day=finished[:10],
            stage="analyse",
            model=model,
            action_id=action.id,
            connection_id=1,
            cost_class="priced",
            reserved_micros=cost_micros,
            actual_micros=cost_micros,
            status="settled",
            created_at=finished,
        )
    )
    session.flush()


def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("an estimate must not make a network request")

    monkeypatch.setattr(httpx.Client, "request", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)


def test_price_list_uses_the_cached_price_and_the_budget_the_action_draws_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_network(monkeypatch)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
        result = estimate(session, "paper_question", now=NOW)

    expected = 8000 * 0.25 + 1800 * 2.00  # micros: tokens times USD per million tokens
    assert (result.units, result.unit_name, result.source) == (1, "questions", "price_list")
    assert result.low_micros == math.floor(ESTIMATE_LOW * expected)
    assert result.high_micros == math.ceil(ESTIMATE_HIGH * expected)
    assert [(use.stage, use.connection, use.model, use.calls) for use in result.uses] == [
        ("answer", "OpenAI", PAID_MODEL, 1)
    ]
    assert (result.budget, result.budget_left_micros) == ("question_limit", 200_000)
    assert not result.shortfall and not result.always_confirm


def test_history_range_is_the_20th_to_80th_percentile_per_unit_times_units(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
        for cost in (1000, 2000, 3000, 4000, 5000):
            _past_action(session, "import", cost * 10, units=10)
        result = estimate(session, "import", now=NOW, units=20)

    assert result.source == "history"
    assert (result.low_micros, result.high_micros) == (1800 * 20, 4200 * 20)


def test_fewer_than_five_actions_in_sixty_days_fall_back_to_the_price_list(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
        for _ in range(4):
            _past_action(session, "import", 10_000)
        _past_action(session, "import", 10_000, days_ago=61)
        _past_action(session, "import", 10_000, outcome="failed")
        result = estimate(session, "import", now=NOW, units=1)

    assert result.source == "price_list"


def test_history_ignores_actions_that_used_a_model_no_longer_bound(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
        for _ in range(4):
            _past_action(session, "import", 10_000)
        _past_action(session, "import", 10_000, model="retired-model")
        assert estimate(session, "import", now=NOW, units=1).source == "price_list"
        _backup(session, "reading", 1, "retired-model")
        assert estimate(session, "import", now=NOW, units=1).source == "history"


def test_unknown_price_shows_units_and_models_and_always_asks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)
    monkeypatch.setattr(llm_client, "_PRICE_CACHES", {})
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "openrouter", "priced", "OpenRouter")
        _bind(session, "reading", 1, "vendor/model")
        result = estimate(session, "draft_extraction", now=NOW)

    assert (result.low_micros, result.high_micros) == (None, None)
    assert result.always_confirm
    assert [(use.connection, use.model, use.calls) for use in result.uses] == [("OpenRouter", "vendor/model", 1)]


def test_a_provider_price_already_cached_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from decimal import Decimal

    cache = llm_client._PriceCache(prices={"vendor/model": (Decimal("0.000001"), Decimal("0.000002"))}, loaded_at=0)
    monkeypatch.setattr(llm_client, "_PRICE_CACHES", {"https://openrouter.ai/api/v1": cache})
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "openrouter", "priced", "OpenRouter")
        _bind(session, "reading", 1, "vendor/model")
        result = estimate(session, "draft_extraction", now=NOW)

    expected = 12000 * 1 + 2000 * 2
    assert result.high_micros == math.ceil(ESTIMATE_HIGH * expected)
    assert not result.always_confirm


def test_same_connection_and_model_are_grouped_across_roles(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
        result = estimate(session, "run_now", now=NOW, units=100)

    assert [(use.connection, use.model, use.calls) for use in result.uses] == [("OpenAI", PAID_MODEL, 18)]


def test_worker_loaded_price_is_available_to_a_fresh_estimate_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from decimal import Decimal

    _no_network(monkeypatch)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "openrouter", "priced", "OpenRouter")
        _bind(session, "reading", 1, "vendor/model")
        save_provider_prices(
            session,
            "https://openrouter.ai/api/v1",
            {"vendor/model": (Decimal("0.000001"), Decimal("0.000002"))},
        )
    monkeypatch.setattr(llm_client, "_PRICE_CACHES", {})
    with sessions.begin() as session:
        result = estimate(session, "draft_extraction", now=NOW)

    assert result.high_micros == math.ceil(ESTIMATE_HIGH * (12000 + 4000))
    assert not result.always_confirm


def test_stored_price_matches_compatible_url_with_trailing_slash_and_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from decimal import Decimal

    _no_network(monkeypatch)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "compatible", "priced", "Own", base_url="https://llm.example.com/v1/?tenant=a")
        _bind(session, "reading", 1, "vendor/model")
        save_provider_prices(
            session, "https://llm.example.com/v1", {"vendor/model": (Decimal("0.000001"), Decimal("0.000002"))}
        )
    monkeypatch.setattr(llm_client, "_PRICE_CACHES", {})
    with sessions.begin() as session:
        result = estimate(session, "draft_extraction", now=NOW)

    assert result.high_micros == math.ceil(ESTIMATE_HIGH * (12000 + 4000))
    with sessions.begin() as session:
        assert session.scalars(text("SELECT base_url FROM provider_prices")).all() == ["https://llm.example.com/v1"]


def test_stale_stored_price_is_not_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from decimal import Decimal

    _no_network(monkeypatch)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "openrouter", "priced", "OpenRouter")
        _bind(session, "reading", 1, "vendor/model")
        save_provider_prices(
            session,
            "https://openrouter.ai/api/v1",
            {"vendor/model": (Decimal("0.000001"), Decimal("0.000002"))},
        )
        session.execute(text("UPDATE provider_prices SET fetched_at = '2026-12-09T12:00:00Z'"))
        result = estimate(session, "draft_extraction", now=NOW)

    assert (result.low_micros, result.high_micros) == (None, None)


def test_free_connection_counts_quota_and_a_paid_backup_widens_only_the_upper_end(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "free", "Free")
        _connection(session, 2, "openai", "priced", "OpenAI")
        _bind(session, "reading", 1, "vendor/free:free")
        _backup(session, "reading", 2, PAID_MODEL)
        result = estimate(session, "import", now=NOW, units=10)

    assert result.low_micros == 0
    backup = math.ceil(ESTIMATE_HIGH * 10 * (3000 * 0.25 + 800 * 2.00))
    assert result.high_micros == backup
    free, paid = result.uses
    assert (free.counted, free.calls, free.quota_left, free.backup) == (True, 10, 50, False)
    assert (paid.counted, paid.connection, paid.backup) == (False, "OpenAI", True)
    assert not result.shortfall


def test_free_only_work_asks_for_no_money_and_draws_on_no_budget(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "free", "Free")
        _bind(session, "answering", 1, "vendor/free:free")
        result = estimate(session, "paper_question", now=NOW)

    assert (result.low_micros, result.high_micros, result.budget) == (0, 0, "none")
    assert not result.always_confirm


def test_a_budget_smaller_than_the_upper_end_warns_with_the_likely_share_done(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100_000)
    with sessions.begin() as session:
        _paid_roles(session)
        expected = 100 * (3000 * 0.25 + 800 * 2.00)
        session.add(
            SpendEntry(
                day=NOW.date().isoformat(),
                stage="analyse",
                model=PAID_MODEL,
                cost_class="priced",
                reserved_micros=0,
                actual_micros=40_000,
                status="settled",
                created_at=STAMP,
            )
        )
        result = estimate(session, "import", now=NOW, units=100)

    left = 100_000 - 40_000
    assert (result.budget, result.budget_left_micros) == ("daily", left)
    assert result.shortfall
    assert result.likely_done_share == round(left / (expected * (ESTIMATE_LOW + ESTIMATE_HIGH) / 2), 2)


def test_a_free_quota_smaller_than_the_expected_calls_is_a_shortfall(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "free", "Free")
        _bind(session, "reading", 1, "vendor/free:free")
        result = estimate(session, "import", now=NOW, units=200)

    assert result.shortfall
    assert result.likely_done_share == 0.25


def test_scheduled_digest_run_uses_the_mean_of_the_last_seven_announcements(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
        paper = 0
        for day, count in enumerate((500, 500, 100, 100, 100, 100, 100, 100)):  # the oldest day is left out
            announcement = Announcement(
                announce_date=f"2026-12-{day + 1:02d}",
                category="astro-ph",
                status="ready",
                attempts=0,
                created_at=STAMP,
            )
            session.add(announcement)
            session.flush()
            for _ in range(count):
                paper += 1
                session.add(
                    Paper(
                        id=paper,
                        arxiv_id=f"2412.{paper:05d}",
                        latest_version=1,
                        title="t",
                        abstract="a",
                        authors="[]",
                        categories="[]",
                        created_at=STAMP,
                        updated_at=STAMP,
                    )
                )
                session.flush()
                session.add(AnnouncementPaper(announcement_id=announcement.id, paper_id=paper, kind="new"))
            session.flush()
        result = estimate(session, "digest_run", now=NOW)

    assert result.units == math.ceil((500 + 6 * 100) / 7)
    assert result.from_recent_announcements
    assert result.source == "price_list"
    assert result.high_micros and result.high_micros > 0
    assert [(use.connection, use.model) for use in result.uses] == [("OpenAI", PAID_MODEL)]


def test_an_estimate_writes_no_ledger_row_and_makes_no_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_network(monkeypatch)
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
    kinds: list[tuple[str, dict[str, int]]] = [
        ("analyse_now", {}),
        ("import", {"units": 3}),
        ("draft_extraction", {}),
        ("run_now", {"units": 20}),
        ("digest_run", {}),
        ("period_search", {"units": 20}),
        ("paper_question", {}),
        ("initial_review", {"units": 100, "judged": 100, "analyses": 5}),
    ]
    with sessions.begin() as session:
        ledger: Callable[[], int] = lambda: session.scalar(select(func.count()).select_from(SpendEntry)) or 0  # noqa: E731
        before = ledger()
        results = [estimate(session, kind, now=NOW, **inputs) for kind, inputs in kinds]
        assert ledger() == before
    assert all(result.high_micros is not None for result in results)


def test_initial_review_numbers_use_ledger_means_through_this_module(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _paid_roles(session)
        result = estimate(session, "initial_review", now=NOW, units=100, judged=80, analyses=4)

    expected = 80 * 400 + 4 * 10_000  # the defaults until the ledger has settled calls
    assert (result.low_micros, result.high_micros) == (
        math.floor(ESTIMATE_LOW * expected),
        math.ceil(ESTIMATE_HIGH * expected),
    )
    assert (result.source, result.budget) == ("price_list", "review_limit")


def test_connection_tests_have_no_estimate(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session, pytest.raises(ValueError):
        estimate(session, "connection_test", now=NOW)
