"""Spend-ledger and paid-call tests."""

from __future__ import annotations

import threading
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.llm import client as client_module
from arxiv_scrubber.adapters.llm.client import (
    LimitReached,
    ModelOutputInvalid,
    OpenAICompatibleChat,
    PriceUnknown,
    ProviderUnavailable,
    Usage,
)
from arxiv_scrubber.adapters.llm.fake import FakeChatModel
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    CallPaper,
    Job,
    Paper,
    PaperVersion,
    Review,
    RoleBinding,
    RoleSwitch,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.composition import serialize_composition
from arxiv_scrubber.services.actions import action_context, open_action
from arxiv_scrubber.services.budget import BudgetReached, committed_micros, paid_call, release, reserve, settle


class Result(BaseModel):
    value: str


def _sessions(tmp_path: Path, *, budget: int) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=budget,
                top_n=40,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=0,
                updated_at="2026-01-01T00:00:00Z",
            )
        )
    return sessions


def test_reservations_count_until_settled_or_released(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions.begin() as session:
        entry = reserve(session, day="2026-01-01", stage="analyse", model="model", estimate_micros=60, job_id=None)
        assert isinstance(entry, SpendEntry)
        assert committed_micros(session, "2026-01-01") == 60
        settle(session, entry, 50)
        assert committed_micros(session, "2026-01-01") == 50
        second = reserve(session, day="2026-01-01", stage="analyse", model="model", estimate_micros=40, job_id=None)
        assert isinstance(second, SpendEntry)
        release(session, second)
        assert committed_micros(session, "2026-01-01") == 50


def test_review_reservations_use_the_review_cap_and_leave_daily_budget_unchanged(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions.begin() as session:
        session.add(
            Review(
                id=1,
                period_start="2026-01-01",
                period_end="2026-01-01",
                status="running",
                limit_micros=100,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        review_entry = reserve(
            session,
            day="2026-01-01",
            stage="judge",
            model="model",
            estimate_micros=100,
            job_id=None,
            review_id=1,
        )
        assert isinstance(review_entry, SpendEntry)
        assert committed_micros(session, "2026-01-01") == 0
        assert committed_micros(session, "2026-01-01", review_id=1) == 100
        refused = reserve(
            session,
            day="2026-01-02",
            stage="judge",
            model="model",
            estimate_micros=1,
            job_id=None,
            review_id=1,
        )
        assert refused == BudgetReached("budget", 100, 100)
        day_entry = reserve(session, day="2026-01-01", stage="analyse", model="model", estimate_micros=100, job_id=None)
        assert isinstance(day_entry, SpendEntry)
        assert committed_micros(session, "2026-01-01") == 100
        assert committed_micros(session, "2026-01-01", review_id=1) == 100


def test_settled_and_released_review_entries_update_only_the_review_cap(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions.begin() as session:
        session.add(
            Review(
                id=1,
                period_start="2026-01-01",
                period_end="2026-01-01",
                status="running",
                limit_micros=100,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        first = reserve(
            session, day="2026-01-01", stage="judge", model="model", estimate_micros=60, job_id=None, review_id=1
        )
        assert isinstance(first, SpendEntry)
        settle(session, first, 40)
        assert committed_micros(session, "2026-01-01", review_id=1) == 40
        second = reserve(
            session, day="2026-01-01", stage="judge", model="model", estimate_micros=60, job_id=None, review_id=1
        )
        assert isinstance(second, SpendEntry)
        release(session, second)
        assert committed_micros(session, "2026-01-01", review_id=1) == 40
        assert committed_micros(session, "2026-01-01") == 0


def test_free_and_subscription_entries_are_ledgered_without_using_daily_or_review_budget(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions.begin() as session:
        session.add_all(
            [
                AIConnection(
                    id=1,
                    kind="api",
                    preset="compatible",
                    label="Free",
                    cost_class="free",
                    status="working",
                    created_at="now",
                ),
                AIConnection(
                    id=2,
                    kind="cli",
                    preset="codex_chatgpt",
                    label="Subscription",
                    cost_class="subscription",
                    status="working",
                    created_at="now",
                ),
            ]
        )
        session.add(
            Review(
                id=1,
                period_start="2026-01-01",
                period_end="2026-01-01",
                status="running",
                limit_micros=100,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        free = reserve(
            session,
            day="2026-01-01",
            stage="analyse",
            model="free-model",
            estimate_micros=999,
            job_id=None,
            cost_class="free",
            connection_id=1,
        )
        subscription = reserve(
            session,
            day="2026-01-01",
            stage="judge",
            model="subscription-model",
            estimate_micros=999,
            job_id=None,
            cost_class="subscription",
            connection_id=2,
            review_id=1,
        )
        assert isinstance(free, SpendEntry) and isinstance(subscription, SpendEntry)
        settle(session, free, actual_micros=0, input_tokens=20, output_tokens=10)
        settle(session, subscription, actual_micros=0, input_tokens=30, output_tokens=15)

        assert committed_micros(session, "2026-01-01") == 0
        assert committed_micros(session, "2026-01-01", review_id=1) == 0
        assert (free.reserved_micros, free.actual_micros, free.input_tokens, free.output_tokens) == (0, 0, 20, 10)
        assert (subscription.reserved_micros, subscription.actual_micros) == (0, 0)


def test_free_entry_with_reported_price_is_reclassified_and_reports_it(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="compatible",
                label="Free",
                cost_class="free",
                status="working",
                created_at="now",
            )
        )
        entry = reserve(
            session,
            day="2026-01-01",
            stage="analyse",
            model="free-model",
            estimate_micros=999,
            job_id=None,
            cost_class="free",
            connection_id=1,
        )
        assert isinstance(entry, SpendEntry)

        assert settle(session, entry, actual_micros=25, input_tokens=20, output_tokens=10) is True
        assert (entry.cost_class, entry.reserved_micros, entry.actual_micros) == ("priced", 0, 25)
        assert committed_micros(session, "2026-01-01") == 25


def test_review_reservations_require_an_existing_review_with_a_limit(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions() as session, pytest.raises(RuntimeError, match="Review does not exist"):
        reserve(session, day="2026-01-01", stage="judge", model="model", estimate_micros=1, job_id=None, review_id=1)

    with sessions.begin() as session:
        session.add(
            Review(
                id=1,
                period_start="2026-01-01",
                period_end="2026-01-01",
                status="estimating",
                limit_micros=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
    with sessions() as session, pytest.raises(RuntimeError, match="Review limit has not been set"):
        reserve(session, day="2026-01-01", stage="judge", model="model", estimate_micros=1, job_id=None, review_id=1)


def test_review_paid_call_does_not_contact_the_provider_when_limit_cannot_fit(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=1_000_000)
    llm = FakeChatModel([({"value": "unused"}, Usage(1, 1, 100))], prices={"model": 100})
    with sessions.begin() as session:
        session.add(
            Review(
                id=1,
                period_start="2026-01-01",
                period_end="2026-01-01",
                status="running",
                limit_micros=99,
                created_at="2026-01-01T00:00:00Z",
            )
        )
    with sessions() as session:
        result = _paid(session, llm, review_id=1)

    assert isinstance(result, BudgetReached)
    assert llm.calls == []


def test_paid_call_skips_http_when_estimate_does_not_fit(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=99)
    llm = FakeChatModel([({"value": "unused"}, Usage(1, 1, 50))], prices={"model": 100})
    with sessions() as session:
        result = paid_call(
            session,
            llm,
            stage="analyse",
            model="model",
            job_id=None,
            system="system",
            user="user",
            schema=Result,
            max_tokens=10,
        )

    assert isinstance(result, BudgetReached)
    assert llm.calls == []


def test_paid_call_settles_actual_cost(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([({"value": "ok"}, Usage(1, 1, 40))], prices={"model": 50})
    with sessions() as session:
        result = paid_call(
            session,
            llm,
            stage="analyse",
            model="model",
            job_id=None,
            system="system",
            user="user",
            schema=Result,
            max_tokens=10,
        )

    assert result == Result(value="ok")
    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.status, entry.reserved_micros, entry.actual_micros) == ("settled", 50, 40)


def test_paid_call_records_safe_journal_columns_and_paper_links(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([({"value": "ok"}, Usage(1, 1, 40))], prices={"model": 50})
    llm.base_url = "https://user:password@provider.test/v1?api_key=redacted"  # type: ignore[attr-defined]
    with sessions() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="compatible",
                label="Primary",
                cost_class="priced",
                status="working",
                created_at="now",
            )
        )
        session.add_all(
            [
                Paper(
                    id=1,
                    arxiv_id="paper-one",
                    latest_version=1,
                    title="Title",
                    abstract="Abstract",
                    authors='["Author"]',
                    categories='["cs.AI"]',
                    submitted_at=None,
                    created_at="now",
                    updated_at="now",
                ),
                Paper(
                    id=2,
                    arxiv_id="paper-two",
                    latest_version=1,
                    title="Title",
                    abstract="Abstract",
                    authors='["Author"]',
                    categories='["cs.AI"]',
                    submitted_at=None,
                    created_at="now",
                    updated_at="now",
                ),
                PaperVersion(id=11, paper_id=1, version=1, created_at="now"),
                PaperVersion(id=12, paper_id=2, version=1, created_at="now"),
            ]
        )
        action = open_action(session, "analyse_now", "button")
        with action_context(action.id):
            assert _paid(
                session,
                llm,
                connection_id=1,
                composition=[("abstract", 2, 120), ("full_text", 1, 2_000)],
                paper_versions=[11, 12],
            ) == Result(value="ok")
        session.commit()

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
        links = list(session.scalars(select(CallPaper).order_by(CallPaper.paper_version_id)))
    assert entry is not None
    assert (
        entry.action_id,
        entry.attempt_kind,
        entry.provider_url,
        entry.connection_label,
        entry.composition,
        entry.outcome,
        entry.duration_ms is not None,
    ) == (
        action.id,
        "first",
        "https://provider.test/v1",
        "Primary",
        '[["abstract",2,120],["full_text",1,2000]]',
        "ok",
        True,
    )
    assert [(link.spend_entry_id, link.paper_version_id) for link in links] == [(entry.id, 11), (entry.id, 12)]


def test_unknown_composition_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown composition kind"):
        serialize_composition([("prompt_text", 1, 5)])


def test_paid_call_marks_a_retried_job_attempt(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([({"value": "ok"}, Usage(1, 1, 40))], prices={"model": 50})
    with sessions() as session:
        job = Job(
            type="analyse_paper",
            payload="{}",
            status="running",
            attempts=2,
            max_attempts=5,
            next_run_at="now",
            created_at="now",
        )
        session.add(job)
        session.flush()
        assert _paid(session, llm, job_id=job.id) == Result(value="ok")

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None and entry.attempt_kind == "retry"


def test_reported_cost_is_recorded_as_reported_and_reserved_amount_as_estimate(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions() as session:
        llm = FakeChatModel([({"value": "ok"}, Usage(1, 1, 40))], prices={"model": 50})
        assert _paid(session, llm) == Result(value="ok")

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
            )
        raise httpx.ReadTimeout("slow", request=request)

    with sessions() as session, pytest.raises(ProviderUnavailable):
        _paid(session, _mock_chat(timeout_handler))

    with sessions() as session:
        entries = session.scalars(select(SpendEntry).order_by(SpendEntry.id)).all()
    assert [(entry.actual_micros, entry.cost_source) for entry in entries] == [(40, "reported"), (50, "estimate")]


def test_free_connection_call_that_the_provider_billed_stays_priced(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([({"value": "ok"}, Usage(1, 1, 25))], prices={"model": 50})
    with sessions() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="compatible",
                label="Free",
                cost_class="free",
                status="working",
                created_at="now",
            )
        )
        assert _paid(session, llm, connection_id=1, cost_class="free") == Result(value="ok")

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.cost_class, entry.actual_micros, entry.cost_source) == ("priced", 25, "reported")


def test_provider_error_body_is_never_stored(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    leaked = "confidential claim text"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
            )
        return httpx.Response(400, json={"error": {"message": f"bad request: {leaked}"}})

    with sessions() as session, pytest.raises(ProviderUnavailable) as raised:
        _paid(session, _mock_chat(handler))

    assert leaked not in str(raised.value)
    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.outcome, entry.provider_status) == ("provider_error", 400)
    stored = " ".join(str(getattr(entry, column.name)) for column in SpendEntry.__table__.columns)
    assert leaked not in stored


def test_paid_call_refuses_an_unpriced_model_before_calling_it(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([({"value": "unused"}, Usage(1, 1, 10))], prices={})
    with sessions() as session:
        with pytest.raises(PriceUnknown):
            paid_call(
                session,
                llm,
                stage="analyse",
                model="unknown",
                job_id=None,
                system="system",
                user="user",
                schema=Result,
                max_tokens=10,
            )

    assert llm.calls == []
    with sessions() as session:
        assert session.scalars(select(SpendEntry)).all() == []


def test_transport_failure_releases_its_reservation(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([ProviderUnavailable("Provider request failed.", never_billed=True)], prices={"model": 50})
    with sessions() as session:
        with pytest.raises(ProviderUnavailable):
            paid_call(
                session,
                llm,
                stage="analyse",
                model="model",
                job_id=None,
                system="system",
                user="user",
                schema=Result,
                max_tokens=10,
            )

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert entry.status == "released"


def _paid(session: Session, llm: object, **overrides: object) -> object:
    arguments: dict[str, object] = {
        "stage": "analyse",
        "model": "model",
        "job_id": None,
        "system": "system",
        "user": "user",
        "schema": Result,
        "max_tokens": 10,
    }
    arguments.update(overrides)
    return paid_call(session, llm, **arguments)  # type: ignore[arg-type]


def test_quota_switches_to_backup_and_ledgers_the_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused primary is not billed; the successful backup owns the ledger row."""
    from arxiv_scrubber.adapters.llm import factory
    from arxiv_scrubber.adapters.llm.factory import ModelSelection

    sessions = _sessions(tmp_path, budget=100)
    primary = FakeChatModel([LimitReached("quota")], prices={"primary": 50})
    backup = FakeChatModel([({"value": "ok"}, Usage(1, 1, 20))], prices={"backup": 50})
    with sessions.begin() as session:
        session.add_all(
            [
                AIConnection(
                    id=1,
                    kind="api",
                    preset="openai",
                    label="Primary",
                    base_url=None,
                    api_key="key",
                    cost_class="priced",
                    status="working",
                    last_error=None,
                    tested_at=None,
                    created_at="now",
                ),
                AIConnection(
                    id=2,
                    kind="api",
                    preset="openai",
                    label="Backup",
                    base_url=None,
                    api_key="key",
                    cost_class="priced",
                    status="working",
                    last_error=None,
                    tested_at=None,
                    created_at="now",
                ),
            ]
        )

    def switch(
        session: Session, stage: str, connection_id: int, reason: str, *, draft_id: int | None = None
    ) -> ModelSelection:
        assert (stage, connection_id, reason, draft_id) == ("analyse", 1, "quota", None)
        connection = session.get(AIConnection, 2)
        assert connection is not None
        session.add(RoleSwitch(role="judging", from_connection_id=1, to_connection_id=2, reason=reason, at="now"))
        session.commit()
        return ModelSelection(backup, "backup", connection)

    monkeypatch.setattr(factory, "switch_after_refusal", switch)
    with sessions() as session:
        result = _paid(session, primary, model="primary", connection_id=1)
        entries = list(session.scalars(select(SpendEntry).order_by(SpendEntry.id)))

    assert result == Result(value="ok")
    assert [(entry.connection_id, entry.status, entry.attempt_kind, entry.outcome) for entry in entries] == [
        (1, "released", "first", "refused"),
        (2, "settled", "switch", "ok"),
    ]
    assert entries[0].actual_micros is None and entries[1].actual_micros == 20


@pytest.mark.parametrize("error", [LimitReached("per_minute"), ModelOutputInvalid(Usage(1, 1, 1), "bad")])
def test_non_durable_failures_do_not_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    sessions = _sessions(tmp_path, budget=100)
    called = False

    def switch(*_: object, **__: object) -> None:
        nonlocal called
        called = True

    from arxiv_scrubber.adapters.llm import factory

    monkeypatch.setattr(factory, "switch_after_refusal", switch)
    replies = [error] if isinstance(error, LimitReached) else [error, error]
    llm = FakeChatModel(replies, prices={"model": 50})
    with sessions() as session:
        if isinstance(error, LimitReached):
            with pytest.raises(LimitReached):
                _paid(session, llm)
        else:
            with pytest.raises(ModelOutputInvalid):
                _paid(session, llm)
    assert not called


def test_exhausted_chain_records_the_switch_and_reraises_the_original_refusal(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    error = LimitReached("quota")
    llm = FakeChatModel([error], prices={"primary": 50})
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="openai",
                label="Primary",
                base_url=None,
                api_key="key",
                cost_class="priced",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="now",
            )
        )
        session.add(RoleBinding(role="judging", connection_id=1, model="primary", evaluated=1))
    with sessions() as session, pytest.raises(LimitReached) as raised:
        _paid(session, llm, stage="screen", model="primary", connection_id=1)
    with sessions() as session:
        switch = session.scalar(select(RoleSwitch))

    assert raised.value is error
    assert switch is not None and (switch.from_connection_id, switch.to_connection_id, switch.reason) == (
        1,
        None,
        "quota",
    )


def test_failure_after_the_request_was_sent_settles_at_the_reserved_amount(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([ProviderUnavailable("Provider returned an unusable chat response.")], prices={"model": 50})
    with sessions() as session, pytest.raises(ProviderUnavailable):
        _paid(session, llm)

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.status, entry.actual_micros) == ("settled", 50)


def test_unexpected_failure_settles_at_the_reserved_amount(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([RuntimeError("boom")], prices={"model": 50})
    with sessions() as session, pytest.raises(RuntimeError):
        _paid(session, llm)

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.status, entry.actual_micros) == ("settled", 50)


def test_unknown_cost_settles_at_the_reserved_amount(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel([({"value": "ok"}, Usage(1, 1, None))], prices={"model": 50})
    with sessions() as session:
        assert _paid(session, llm) == Result(value="ok")

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.status, entry.actual_micros) == ("settled", 50)


def _mock_chat(handler: object) -> OpenAICompatibleChat:
    return OpenAICompatibleChat(
        "https://provider.test/v1",
        "test-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),  # type: ignore[arg-type]
        sleep=lambda _: None,
    )


def test_garbage_200_body_settles_at_the_reserved_amount(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
            )
        return httpx.Response(200, content=b"<html>not a chat reply</html>")

    with sessions() as session, pytest.raises(ProviderUnavailable):
        _paid(session, _mock_chat(handler))

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.status, entry.reserved_micros, entry.actual_micros) == ("settled", 50, 50)


def test_price_lookup_failure_after_the_reply_settles_at_the_reserved_amount(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    models_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal models_requests
        if request.url.path == "/v1/models":
            models_requests += 1
            if models_requests == 1:
                return httpx.Response(
                    200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
                )
            return httpx.Response(401)
        # The price list expires while the request is in flight, so pricing the reply needs a failing request.
        client_module._PRICE_CACHES["https://provider.test/v1"].loaded_at = None
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"value":"ok"}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    with sessions() as session, pytest.raises(ProviderUnavailable) as captured:
        _paid(session, _mock_chat(handler))

    assert captured.value.never_billed is False
    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.status, entry.actual_micros) == ("settled", 50)


def test_connect_error_releases_the_reservation(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
            )
        raise httpx.ConnectError("refused", request=request)

    with sessions() as session, pytest.raises(ProviderUnavailable):
        _paid(session, _mock_chat(handler))

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
        assert entry is not None
        assert entry.status == "released"
        assert committed_micros(session, entry.day) == 0


def test_read_timeout_settles_at_the_reserved_amount(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
            )
        raise httpx.ReadTimeout("slow", request=request)

    with sessions() as session, pytest.raises(ProviderUnavailable):
        _paid(session, _mock_chat(handler))

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert (entry.status, entry.actual_micros) == ("settled", 50)


def test_http_error_status_releases_the_reservation(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
            )
        return httpx.Response(400)

    with sessions() as session, pytest.raises(ProviderUnavailable):
        _paid(session, _mock_chat(handler))

    with sessions() as session:
        entry = session.scalar(select(SpendEntry))
    assert entry is not None
    assert entry.status == "released"


class _SlowModel:
    """Holds each request open until released, recording how many requests were made."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.proceed = threading.Event()
        self.requests = 0

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        return 60

    def complete_json(self, **_: object) -> tuple[Result, Usage]:
        self.requests += 1
        self.started.set()
        assert self.proceed.wait(timeout=10)
        return Result(value="ok"), Usage(1, 1, 60)


def test_concurrent_paid_calls_make_one_request_without_locking_errors(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = _SlowModel()
    outcomes: dict[str, object] = {}

    def call(name: str) -> None:
        try:
            with sessions() as session:
                outcomes[name] = _paid(session, llm)
        except Exception as error:  # reported through the assertions below
            outcomes[name] = error

    first = threading.Thread(target=call, args=("first",))
    first.start()
    assert llm.started.wait(timeout=10)
    # The first call is now inside the model; the second must neither block on nor collide with its lock.
    second = threading.Thread(target=call, args=("second",))
    second.start()
    second.join(timeout=10)
    assert not second.is_alive()
    llm.proceed.set()
    first.join(timeout=10)

    assert outcomes["first"] == Result(value="ok")
    assert isinstance(outcomes["second"], BudgetReached)
    assert llm.requests == 1


def test_repair_is_skipped_when_budget_fits_only_first_request(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=50)
    invalid = ModelOutputInvalid(Usage(1, 1, 20), "bad response")
    llm = FakeChatModel([invalid, ({"value": "fixed"}, Usage(1, 1, 20))], prices={"model": 50})
    with sessions() as session:
        result = paid_call(
            session,
            llm,
            stage="analyse",
            model="model",
            job_id=None,
            system="system",
            user="user",
            schema=Result,
            max_tokens=10,
        )

    assert result == BudgetReached("budget", 20, 50)
    assert len(llm.calls) == 1
    with sessions() as session:
        entries = session.scalars(select(SpendEntry)).all()
    assert [(entry.status, entry.actual_micros) for entry in entries] == [("settled", 20)]


def test_mock_transport_skips_repair_request_when_only_first_reservation_fits(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=50)
    paid_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal paid_requests
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]},
            )
        paid_requests += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "not json"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.00002},
            },
        )

    llm = OpenAICompatibleChat(
        "https://provider.test/v1", "test-key", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    with sessions() as session:
        result = paid_call(
            session,
            llm,
            stage="analyse",
            model="model",
            job_id=None,
            system="system",
            user="user",
            schema=Result,
            max_tokens=10,
        )

    assert isinstance(result, BudgetReached) and result.which == "budget"
    assert paid_requests == 1
    with sessions() as session:
        entries = session.scalars(select(SpendEntry)).all()
    assert len(entries) == 1
    assert entries[0].status == "settled"


def test_repair_gets_a_second_reservation_and_settles_both_calls(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    llm = FakeChatModel(
        [ModelOutputInvalid(Usage(1, 1, None), "bad"), ({"value": "fixed"}, Usage(1, 1, 30))], prices={"model": 50}
    )
    with sessions() as session:
        result = paid_call(
            session,
            llm,
            stage="analyse",
            model="model",
            job_id=None,
            system="system",
            user="user",
            schema=Result,
            max_tokens=10,
        )

    assert result == Result(value="fixed")
    assert llm.calls[1]["repair_of"] == "bad"
    with sessions() as session:
        entries = session.scalars(select(SpendEntry).order_by(SpendEntry.id)).all()
    assert [(entry.status, entry.actual_micros, entry.attempt_kind, entry.outcome) for entry in entries] == [
        ("settled", 50, "first", "invalid_reply"),
        ("settled", 30, "repair", "ok"),
    ]


def test_concurrent_reservations_cannot_both_exceed_budget(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    barrier = threading.Barrier(2)
    results: list[bool] = []

    def attempt() -> None:
        with sessions() as session:
            barrier.wait()
            entry = reserve(session, day="2026-01-01", stage="analyse", model="model", estimate_micros=60, job_id=None)
            session.commit()
            results.append(isinstance(entry, SpendEntry))

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(results) == [False, True]


def test_only_budget_service_invokes_chat_completion() -> None:
    source_root = Path(__file__).parents[2] / "src"
    callers = [
        path
        for path in source_root.rglob("*.py")
        if ".complete_json(" in path.read_text(encoding="utf-8")
        and path != source_root / "arxiv_scrubber/services/budget.py"
    ]
    assert callers == []


def test_reply_without_content_settles_the_cost_and_is_repaired_once(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=1_000_000)
    chats = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chats
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "model", "pricing": {"prompt": "0", "completion": "0.000005"}}]}
            )
        chats += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": None}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 10, "cost": 0.00004},
            },
        )

    with sessions() as session, pytest.raises(ModelOutputInvalid):
        _paid(session, _mock_chat(handler))

    assert chats == 2
    with sessions() as session:
        entries = session.scalars(select(SpendEntry)).all()
    assert [(entry.status, entry.actual_micros) for entry in entries] == [("settled", 40), ("settled", 40)]


def _answer(session: Session, estimate: int, **overrides: object) -> SpendEntry | BudgetReached:
    arguments: dict[str, object] = {
        "day": "2026-01-01",
        "stage": "answer",
        "model": "model",
        "estimate_micros": estimate,
        "job_id": None,
        "stage_cap_micros": 50,
    }
    arguments.update(overrides)
    return reserve(session, **arguments)  # type: ignore[arg-type]


def test_stage_cap_refuses_and_names_the_question_limit(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=1000)
    with sessions.begin() as session:
        other = reserve(session, day="2026-01-01", stage="analyse", model="model", estimate_micros=400, job_id=None)
        first = _answer(session, 30)
        refused = _answer(session, 30)

        assert isinstance(other, SpendEntry) and isinstance(first, SpendEntry)
        assert refused == BudgetReached("question_limit", 30, 50)
        assert committed_micros(session, "2026-01-01", stage="answer") == 30
        assert committed_micros(session, "2026-01-01") == 430
        assert isinstance(_answer(session, 20), SpendEntry)


def test_budget_refusal_wins_over_the_stage_cap(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions.begin() as session:
        reserve(session, day="2026-01-01", stage="analyse", model="model", estimate_micros=90, job_id=None)
        refused = _answer(session, 20, stage_cap_micros=1000)
        assert refused == BudgetReached("budget", 90, 100)
        # Budget below the stored limit: the budget binds first even when the stage cap would also refuse.
        assert _answer(session, 20, stage_cap_micros=10) == BudgetReached("budget", 90, 100)


def test_free_and_subscription_calls_are_not_capped(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=100)
    with sessions.begin() as session:
        for cost_class in ("free", "subscription"):
            entry = _answer(session, 999, cost_class=cost_class, stage_cap_micros=0)
            assert isinstance(entry, SpendEntry) and entry.reserved_micros == 0


def test_paid_call_reports_the_question_limit_for_the_first_reservation(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=1000)
    llm = FakeChatModel([({"value": "unused"}, Usage(1, 1, 60))], prices={"model": 60})
    with sessions() as session:
        result = _paid(session, llm, stage="answer", stage_cap_micros=50)

    assert result == BudgetReached("question_limit", 0, 50)
    assert llm.calls == []


def test_paid_call_reports_the_question_limit_when_the_repair_does_not_fit(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=1000)
    invalid = ModelOutputInvalid(Usage(1, 1, 20), "bad response")
    llm = FakeChatModel([invalid, ({"value": "fixed"}, Usage(1, 1, 20))], prices={"model": 50})
    with sessions() as session:
        result = _paid(session, llm, stage="answer", stage_cap_micros=60)

    assert result == BudgetReached("question_limit", 20, 60)
    assert len(llm.calls) == 1


def test_concurrent_capped_reservations_never_overshoot_the_stage_cap(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=1000)
    barrier = threading.Barrier(4)
    results: list[SpendEntry | BudgetReached] = []

    def attempt() -> None:
        with sessions() as session:
            barrier.wait()
            outcome = _answer(session, 30)
            session.commit()
            results.append(outcome)

    threads = [threading.Thread(target=attempt) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(isinstance(outcome, SpendEntry) for outcome in results) == 1
    with sessions() as session:
        assert committed_micros(session, "2026-01-01", stage="answer") == 30
