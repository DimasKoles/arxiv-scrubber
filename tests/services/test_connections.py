"""Connection create, test and delete tests with recorded provider fakes."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.llm.client import ProviderUnavailable
from arxiv_scrubber.adapters.store.db import make_engine, session_factory, utcnow_iso
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Job,
    RoleBackup,
    RoleBinding,
    RoleSwitch,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.cli_runner.client import RunnerError
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.errors import ConnectionInvalid
from arxiv_scrubber.services import connections

KEY = "sk-key-that-must-not-leak"
RAW = "raw-provider-text-that-must-not-leak"
HAIKU = "anthropic/claude-haiku-5.5"


def _sessions(tmp_path: Path, *, budget: int = 1_000_000) -> sessionmaker[Session]:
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


def _provider(
    *,
    models: list[dict[str, object]],
    chat: Callable[[httpx.Request], httpx.Response] | None = None,
    list_status: int = 200,
) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(list_status, json={"data": models}, text=RAW if list_status != 200 else None)
        assert request.headers["authorization"] == f"Bearer {KEY}"
        if chat is not None:
            return chat(request)
        return _ok_reply()

    return httpx.Client(transport=httpx.MockTransport(handler))


def _ok_reply(cost: float | None = None) -> httpx.Response:
    usage: dict[str, object] = {"prompt_tokens": 10, "completion_tokens": 4}
    if cost is not None:
        usage["cost"] = cost
    return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}], "usage": usage})


def _priced(model: str, prompt: str = "0.000001", completion: str = "0.000002") -> dict[str, object]:
    return {"id": model, "pricing": {"prompt": prompt, "completion": completion}}


def _openrouter_models() -> list[dict[str, object]]:
    return [_priced("anthropic/claude-haiku-5.5"), _priced("openai/gpt-6.1-terra")]


def _new(session: Session, preset: str, *, base_url: str | None = None) -> AIConnection:
    return connections.create(session, preset=preset, label="Mine", api_key=KEY, base_url=base_url)


def test_create_validates_and_saves_untested(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        assert (connection.status, connection.cost_class, connection.base_url) == ("untested", None, None)
        for bad in (
            {"preset": "nope", "label": "x", "api_key": KEY},
            {"preset": "openrouter", "label": " ", "api_key": KEY},
            {"preset": "openrouter", "label": "x" * 81, "api_key": KEY},
            {"preset": "openrouter", "label": "x", "api_key": " "},
            {"preset": "compatible", "label": "x", "api_key": KEY, "base_url": "ftp://x"},
        ):
            with pytest.raises(ConnectionInvalid):
                connections.create(session, **bad)  # type: ignore[arg-type]


class _Runner:
    def __init__(self, reply: str | RunnerError) -> None:
        self.reply = reply

    def run(self, *, model: str, system: str, user: str, schema: dict[str, object]) -> str:
        if isinstance(self.reply, RunnerError):
            raise self.reply
        return self.reply


def test_cli_connection_uses_the_subscription_ledger_and_codex_judging_model(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=0)
    with sessions() as session:
        connection = connections.create_cli(session)
        result = connections.test_cli(session, connection.id, runner=_Runner('{"ok": true}'))  # type: ignore[arg-type]

        assert (result.ok, result.model, result.cost_class) == (True, "gpt-5.6-terra", "subscription")
        entry = session.scalars(select(SpendEntry)).one()
        assert (connection.kind, connection.api_key, entry.cost_class, entry.actual_micros) == (
            "cli",
            None,
            "subscription",
            0,
        )


@pytest.mark.parametrize(
    ("reply", "error"),
    [(RunnerError("signed_out"), connections.SIGN_IN_EXPIRED), (RunnerError("limit"), connections.FREE_LIMIT_USED)],
)
def test_cli_connection_maps_sign_in_and_limit_errors(tmp_path: Path, reply: RunnerError, error: str) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = connections.create_cli(session)
        result = connections.test_cli(session, connection.id, runner=_Runner(reply))  # type: ignore[arg-type]

        assert (result.ok, result.error, connection.status) == (False, error, "failing")


def test_retesting_the_same_cli_connection_restores_its_role_bindings_and_paused_digest_work(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = connections.create_cli(session)
        session.add(RoleBinding(role="judging", connection_id=connection.id, model="gpt-5.6-terra", evaluated=0))
        paused = _paused_job(session, "screen")
        session.commit()

        failed = connections.test_cli(session, connection.id, runner=_Runner(RunnerError("signed_out")))  # type: ignore[arg-type]
        restored = connections.test_cli(session, connection.id, runner=_Runner('{"ok": true}'))  # type: ignore[arg-type]

        assert (failed.error, restored.ok, connection.status) == (connections.SIGN_IN_EXPIRED, True, "working")
        assert session.get(RoleBinding, "judging").connection_id == connection.id  # type: ignore[union-attr]
        assert paused.paused_reason is None and paused.next_run_at != LATER


def test_cli_connection_keeps_a_model_unavailable_explanation_only_in_the_probe_result(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = connections.create_cli(session)
        result = connections.test_cli(  # type: ignore[arg-type]
            session,
            connection.id,
            runner=_Runner(RunnerError("model_unavailable", "model is not available on this plan")),
        )

        assert (result.error, result.detail, connection.last_error) == (
            connections.MODEL_UNAVAILABLE,
            "model is not available on this plan",
            connections.MODEL_UNAVAILABLE,
        )


def test_provider_reported_price_makes_a_priced_connection_and_ledgers_the_call(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        client = _provider(models=_openrouter_models())

        result = connections.test(session, connection.id, client=client)

        assert (result.ok, result.cost_class, result.model) == (True, "priced", "anthropic/claude-haiku-5.5")
        assert (connection.status, connection.cost_class, connection.last_error) == ("working", "priced", None)
        entries = list(session.scalars(select(SpendEntry)))
        assert len(entries) == 2
        entry = entries[-1]
        assert (entry.connection_id, entry.cost_class, entry.status) == (connection.id, "priced", "settled")


def test_provider_price_zero_gives_a_free_connection_with_nothing_reserved(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, budget=0)
    with sessions() as session:
        connection = _new(session, "openrouter_free")
        client = _provider(models=[_priced("openrouter/free", "0", "0")])

        result = connections.test(session, connection.id, client=client)

        assert (result.ok, result.cost_class) == (True, "free")
        entry = session.scalars(select(SpendEntry)).one()
        assert (entry.cost_class, entry.reserved_micros, entry.actual_micros) == ("free", 0, 0)


def test_free_router_answering_through_a_paid_model_is_reclassified_priced(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter_free")
        client = _provider(models=[_priced("openrouter/free", "0", "0")], chat=lambda _: _ok_reply(cost=0.0002))

        result = connections.test(session, connection.id, client=client)

        assert (result.ok, result.cost_class) == (True, "priced")
        assert connection.cost_class == "priced"
        assert session.scalars(select(SpendEntry)).one().cost_class == "priced"


def test_free_gemini_key_is_priced_from_its_table(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "gemini")
        # Google reports no price: the models are listed bare, and the table prices the call.
        client = _provider(models=[{"id": "models/gemini-3.8-flash"}])

        result = connections.test(session, connection.id, client=client)

        assert (result.ok, result.cost_class, result.model) == (True, "priced", "gemini-3.8-flash")
        assert session.scalars(select(SpendEntry)).one().actual_micros == 45


def test_connection_test_calls_each_distinct_bound_model(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    called_models: list[str] = []

    def chat(request: httpx.Request) -> httpx.Response:
        called_models.append(json.loads(request.content)["model"])
        return _ok_reply()

    with sessions() as session:
        connection = _new(session, "openai")
        result = connections.test(
            session,
            connection.id,
            client=_provider(models=[{"id": "gpt-5-mini"}, {"id": "gpt-6.1-terra"}], chat=chat),
        )

        assert result.ok
        assert called_models == ["gpt-5-mini", "gpt-6.1-terra"]


def test_transient_retest_keeps_a_working_connection_and_its_roles(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        connections.test(session, connection.id, client=_provider(models=_openrouter_models()))
        session.add(RoleBinding(role="reading", connection_id=connection.id, model=HAIKU, evaluated=1))
        session.commit()

        result = connections.test(
            session,
            connection.id,
            client=_provider(models=_openrouter_models(), chat=_status(503)),
            model=HAIKU,
        )

        assert (result.ok, result.error, result.model, result.kept_working) == (
            False,
            connections.PROVIDER_UNAVAILABLE,
            HAIKU,
            True,
        )
        assert (connection.status, connection.last_error) == ("working", connections.PROVIDER_UNAVAILABLE)
        assert session.get(RoleBinding, "reading").connection_id == connection.id  # type: ignore[union-attr]


def test_connection_test_uses_its_own_ledger_stage(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")

        connections.test(session, connection.id, client=_provider(models=_openrouter_models()))

        assert {entry.stage for entry in session.scalars(select(SpendEntry))} == {"connection_test"}


def test_model_404_names_the_model_without_retaining_provider_text(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "gemini")

        result = connections.test(
            session,
            connection.id,
            client=_provider(models=[{"id": "gemini-3.8-flash"}], chat=_status(404)),
        )

        assert (result.error, result.error_model, result.error_status) == (
            connections.MODEL_UNAVAILABLE,
            "gemini-3.8-flash",
            404,
        )
        assert connection.last_error == connections.MODEL_UNAVAILABLE


def test_gemini_uses_the_next_listed_candidate_after_a_404_without_reprobing_it(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    called_models: list[str] = []

    def chat(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        called_models.append(model)
        return _status(404)(request) if model == "gemini-3.8-flash" else _ok_reply()

    with sessions() as session:
        connection = _new(session, "gemini")
        result = connections.test(
            session,
            connection.id,
            client=_provider(models=[{"id": "gemini-3.8-flash"}, {"id": "gemini-3.6-flash"}], chat=chat),
        )
        connections.bind_defaults(session, connection, result.model, role_models=result.role_models)

        assert result.ok
        assert result.role_models == {"reading": "gemini-3.6-flash", "judging": "gemini-3.6-flash"}
        assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash"]
        bindings = {
            (binding.role, binding.model, binding.evaluated) for binding in session.scalars(select(RoleBinding))
        }
        assert bindings == {
            ("reading", "gemini-3.6-flash", 0),
            ("judging", "gemini-3.6-flash", 0),
        }


def test_gemini_reports_the_last_candidate_when_all_listed_candidates_are_unavailable(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "gemini")
        result = connections.test(
            session,
            connection.id,
            client=_provider(
                models=[{"id": f"gemini-{version}-flash"} for version in ("3.8", "3.6", "2.5")],
                chat=_status(404),
            ),
        )

        assert (result.ok, result.error, result.error_model, result.error_status) == (
            False,
            connections.MODEL_UNAVAILABLE,
            "gemini-2.5-flash",
            404,
        )


def test_gemini_chosen_model_is_the_only_one_tried_and_serves_both_roles(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    called_models: list[str] = []

    def chat(request: httpx.Request) -> httpx.Response:
        called_models.append(json.loads(request.content)["model"])
        return _ok_reply()

    with sessions() as session:
        connection = _new(session, "gemini")
        listed = [{"id": f"gemini-{version}-flash"} for version in ("3.8", "3.6", "2.5")]
        result = connections.test(
            session, connection.id, client=_provider(models=listed, chat=chat), model="gemini-2.5-flash"
        )

        assert result.ok
        assert result.role_models == {"reading": "gemini-2.5-flash", "judging": "gemini-2.5-flash"}
        assert called_models == ["gemini-2.5-flash"]


def test_gemini_chosen_model_that_answers_404_fails_without_falling_back(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    called_models: list[str] = []

    def chat(request: httpx.Request) -> httpx.Response:
        called_models.append(json.loads(request.content)["model"])
        return _status(404)(request)

    with sessions() as session:
        connection = _new(session, "gemini")
        listed = [{"id": "gemini-3.8-flash"}, {"id": "gemini-3.6-flash"}]
        result = connections.test(
            session, connection.id, client=_provider(models=listed, chat=chat), model="gemini-3.6-flash"
        )

        assert (result.ok, result.error, result.error_model) == (
            False,
            connections.MODEL_UNAVAILABLE,
            "gemini-3.6-flash",
        )
        assert called_models == ["gemini-3.6-flash"]


def test_gemini_stops_on_a_bad_key_without_trying_a_fallback(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    called_models: list[str] = []

    def chat(request: httpx.Request) -> httpx.Response:
        called_models.append(json.loads(request.content)["model"])
        return _status(401)(request)

    with sessions() as session:
        connection = _new(session, "gemini")
        result = connections.test(
            session,
            connection.id,
            client=_provider(models=[{"id": "gemini-3.8-flash"}, {"id": "gemini-3.6-flash"}], chat=chat),
        )

        assert (result.ok, result.error) == (False, connections.BAD_KEY)
        assert called_models == ["gemini-3.8-flash"]


@pytest.mark.parametrize(
    ("status", "reason", "expected"),
    [
        (400, "API_KEY_INVALID", connections.BAD_KEY),
        (403, "PERMISSION_DENIED", connections.GEMINI_API_DISABLED),
        (403, "SERVICE_DISABLED", connections.GEMINI_API_DISABLED),
        (404, None, connections.MODEL_UNAVAILABLE),
    ],
)
def test_provider_status_reasons_are_classified_safely(status: int, reason: str | None, expected: str) -> None:
    assert connections._classify(ProviderUnavailable("fixed", status_code=status, reason=reason)) == expected


def test_compatible_provider_price_under_a_models_prefix_is_found(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "compatible", base_url="https://models.example.com/v1")
        client = _provider(models=[_priced("models/known")])

        result = connections.test(session, connection.id, client=client)

        assert (result.ok, result.cost_class, result.model) == (True, "priced", "known")


def test_local_compatible_endpoint_is_free(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "compatible", base_url="http://localhost:11434/v1")
        client = _provider(models=[{"id": "llama"}])

        result = connections.test(session, connection.id, client=client)

        assert (result.ok, result.cost_class, result.model) == (True, "free", "llama")


def test_a_model_with_no_known_price_is_refused_without_a_call(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "compatible", base_url="https://models.example.com/v1")
        client = _provider(models=[{"id": "mystery"}], chat=lambda _: pytest.fail("no call without a price"))

        result = connections.test(session, connection.id, client=client)

        assert (result.ok, result.error) == (False, connections.NO_KNOWN_PRICE)
        assert (connection.status, connection.cost_class) == ("failing", None)
        assert session.scalars(select(SpendEntry)).all() == []


def _status(status: int) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _: httpx.Response(status, text=RAW)


def _timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    ("list_status", "chat", "models", "expected"),
    [
        (401, None, [], connections.BAD_KEY),
        (200, _status(401), [_priced("anthropic/claude-haiku-5.5")], connections.BAD_KEY),
        (200, _status(402), [_priced("anthropic/claude-haiku-5.5")], connections.NO_CREDIT),
        (
            200,
            lambda _: httpx.Response(429, text=f"You exceeded your current quota {RAW}"),
            [_priced("anthropic/claude-haiku-5.5")],
            connections.FREE_LIMIT_USED,
        ),
        (200, None, [_priced("other/model")], connections.MODEL_UNAVAILABLE),
        (200, _status(404), [_priced("anthropic/claude-haiku-5.5")], connections.MODEL_UNAVAILABLE),
        (200, _status(503), [_priced("anthropic/claude-haiku-5.5")], connections.PROVIDER_UNAVAILABLE),
        (200, _timeout, [_priced("anthropic/claude-haiku-5.5")], connections.NO_ANSWER),
        (
            200,
            lambda _: httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}),
            [_priced("anthropic/claude-haiku-5.5")],
            connections.BAD_REPLY,
        ),
    ],
)
def test_each_failure_is_named_and_the_working_connection_stays_in_use(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    list_status: int,
    chat: Callable[[httpx.Request], httpx.Response] | None,
    models: list[dict[str, object]],
    expected: str,
) -> None:
    sessions = _sessions(tmp_path)
    caplog.set_level(logging.DEBUG)
    with sessions() as session:
        working = _new(session, "openrouter")
        connections.test(session, working.id, client=_provider(models=_openrouter_models()))
        session.add(RoleBinding(role="reading", connection_id=working.id, model="m", evaluated=1))
        session.commit()
        candidate = _new(session, "openrouter")

        result = connections.test(
            session, candidate.id, client=_provider(models=models, chat=chat, list_status=list_status)
        )

        assert (result.ok, result.error) == (False, expected)
        assert (candidate.status, candidate.last_error) == ("failing", expected)
        assert (working.status, working.cost_class) == ("working", "priced")
        binding = session.get(RoleBinding, "reading")
        assert binding is not None and binding.connection_id == working.id
        assert expected.startswith("connection.error.")
        assert RAW not in " ".join([candidate.last_error or "", caplog.text])
        assert KEY not in " ".join([candidate.last_error or "", caplog.text, json.dumps(result.__dict__, default=repr)])


@pytest.mark.parametrize(
    ("chat", "kept"),
    [
        (_status(503), True),
        (_status(429), True),
        (_timeout, True),
        (lambda _: httpx.Response(429, text=f"You exceeded your current quota {RAW}"), True),
        (_status(401), False),
        (_status(402), False),
        (_status(400), False),
        (lambda _: httpx.Response(429, text=f"Your credit balance is too low {RAW}"), False),
    ],
)
def test_only_a_transient_failure_keeps_a_working_connection_working(
    tmp_path: Path, chat: Callable[[httpx.Request], httpx.Response], kept: bool
) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        connections.test(session, connection.id, client=_provider(models=_openrouter_models()))

        result = connections.test(
            session, connection.id, client=_provider(models=_openrouter_models(), chat=chat), model=HAIKU
        )

        assert not result.ok
        assert (result.kept_working, connection.status) == (kept, "working" if kept else "failing")


def test_credit_and_quota_refusals_on_a_429_keep_their_own_messages(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        credit = connections.test(
            session,
            connection.id,
            client=_provider(
                models=_openrouter_models(),
                chat=lambda _: httpx.Response(429, text=f"Your credit balance is too low {RAW}"),
            ),
        )
        quota = connections.test(
            session,
            connection.id,
            client=_provider(
                models=_openrouter_models(),
                chat=lambda _: httpx.Response(429, text=f"You exceeded your current quota {RAW}"),
            ),
        )

        assert (credit.error, credit.error_status) == (connections.NO_CREDIT, 429)
        assert (quota.error, quota.error_status) == (connections.FREE_LIMIT_USED, 429)


def test_the_probe_totals_cover_the_probe_of_every_role_model(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openai")

        result = connections.test(
            session,
            connection.id,
            client=_provider(models=[{"id": "gpt-5-mini"}, {"id": "gpt-6.1-terra"}], chat=lambda _: _ok_reply(0.5)),
        )

        entries = session.scalars(select(SpendEntry).where(SpendEntry.stage == "connection_test")).all()
        assert len(entries) == 2
        assert (result.input_tokens, result.output_tokens) == (20, 8)
        assert result.cost_micros == sum(entry.actual_micros or 0 for entry in entries) > 0


def test_delete_is_refused_while_a_role_uses_the_connection(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        bound, spare = _new(session, "openrouter"), _new(session, "openai")
        session.add(RoleBinding(role="judging", connection_id=bound.id, model="m", evaluated=0))
        session.commit()

        with pytest.raises(ConnectionInvalid):
            connections.delete(session, bound.id)
        connections.delete(session, spare.id)

        assert session.get(AIConnection, bound.id) is not None
        assert session.get(AIConnection, spare.id) is None


def test_delete_removes_its_switch_history_before_deleting_the_connection(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        session.add(
            RoleSwitch(
                role="reading", from_connection_id=connection.id, to_connection_id=None, reason="quota", at="now"
            )
        )
        session.commit()

        connections.delete(session, connection.id)

        assert session.get(AIConnection, connection.id) is None
        assert list(session.scalars(select(RoleSwitch))) == []


LATER = "2999-01-01T00:00:00Z"


def _paused_job(session: Session, job_type: str) -> Job:
    job = Job(
        type=job_type,
        payload="{}",
        status="queued",
        attempts=0,
        max_attempts=5,
        next_run_at=LATER,
        paused_reason="limit_reached",
        created_at="2026-01-01T00:00:00Z",
    )
    session.add(job)
    session.flush()
    return job


def test_a_working_test_resumes_paused_digest_jobs_of_its_roles_only(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        judging, reading = _new(session, "openrouter"), _new(session, "openrouter")
        session.add_all(
            [
                RoleBinding(role="judging", connection_id=judging.id, model="m", evaluated=0),
                RoleBinding(role="reading", connection_id=reading.id, model="m", evaluated=0),
            ]
        )
        screen, analyse = _paused_job(session, "screen"), _paused_job(session, "analyse_paper")
        session.commit()
        before = utcnow_iso()

        result = connections.test(session, reading.id, client=_provider(models=_openrouter_models()))

        assert result.ok
        assert (screen.next_run_at, screen.paused_reason) == (LATER, "limit_reached")  # judging is not bound here
        assert analyse.paused_reason is None and before <= analyse.next_run_at <= utcnow_iso()

        result = connections.test(session, judging.id, client=_provider(models=_openrouter_models()))

        assert result.ok
        assert screen.paused_reason is None and before <= screen.next_run_at <= utcnow_iso()


def test_binding_a_missing_role_to_a_working_connection_resumes_the_paused_jobs(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        working, failing = _new(session, "openrouter"), _new(session, "openrouter")
        connections.test(session, working.id, client=_provider(models=_openrouter_models()))
        failing.status = "failing"
        screen = _paused_job(session, "screen")  # paused as signed out because no judging role was bound
        session.commit()
        before = utcnow_iso()

        with pytest.raises(ConnectionInvalid):
            connections.bind_role(session, "judging", failing.id, "m")
        assert (screen.next_run_at, screen.paused_reason) == (
            LATER,
            "limit_reached",
        )  # a failing connection resumes nothing

        connections.bind_role(session, "judging", working.id, "m")

        binding = session.get(RoleBinding, "judging")
        assert binding is not None and (binding.connection_id, binding.model) == (working.id, "m")
        assert screen.paused_reason is None and before <= screen.next_run_at <= utcnow_iso()


def test_default_roles_from_a_first_connection_resume_jobs_paused_without_a_connection(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        screen = _paused_job(session, "screen")
        screen.paused_reason = "signed_out"
        session.commit()
        before = utcnow_iso()

        result = connections.test(session, connection.id, client=_provider(models=_openrouter_models()))
        connections.bind_defaults(session, connection, result.model)

        assert result.ok
        assert {binding.role for binding in session.scalars(select(RoleBinding))} == {"reading", "judging"}
        assert screen.paused_reason is None and before <= screen.next_run_at <= utcnow_iso()


def test_default_roles_skip_an_overlong_compatible_model_id(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "compatible", base_url="https://models.example.com/v1")
        model = "m" * (connections._MODEL_MAX + 1)

        result = connections.test(session, connection.id, client=_provider(models=[_priced(model)]))
        connections.bind_defaults(session, connection, result.model)

        assert result.ok
        assert session.scalars(select(RoleBinding)).all() == []


def test_successful_backup_test_clears_unavailability_and_resumes_paused_work(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        primary, backup = _new(session, "openrouter"), _new(session, "openrouter")
        backup.unavailable_until = "9999-12-31T00:00:00Z"
        session.add_all(
            [
                RoleBinding(role="judging", connection_id=primary.id, model="m", evaluated=0),
                RoleBackup(role="judging", position=1, connection_id=backup.id, model="backup", allow_paid=0),
            ]
        )
        screen = _paused_job(session, "screen")
        session.commit()

        result = connections.test(session, backup.id, client=_provider(models=_openrouter_models()))

        assert result.ok
        assert backup.unavailable_until is None
        assert screen.paused_reason is None and screen.next_run_at != LATER


def test_role_chain_and_backup_edits_keep_positions_and_paid_opt_in(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        primary, first, second = _new(session, "openrouter"), _new(session, "openrouter"), _new(session, "openrouter")
        session.add(RoleBinding(role="judging", connection_id=primary.id, model="primary", evaluated=0))
        session.commit()
        connections.add_backup(session, "judging", first.id, " first ", allow_paid=True)
        connections.add_backup(session, "judging", second.id, "second")

        assert [(item[0].id, item[1], item[2], item[3]) for item in connections.role_chain(session, "judging")] == [
            (primary.id, "primary", True, None),
            (first.id, "first", True, 1),
            (second.id, "second", False, 2),
        ]
        connections.move_backup(session, "judging", 2, -1)
        connections.remove_backup(session, "judging", 1)

        assert [(item[0].id, item[3]) for item in connections.role_chain(session, "judging")] == [
            (primary.id, None),
            (first.id, 1),
        ]


def test_switches_today_uses_the_researchers_local_day(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        connection = _new(session, "openrouter")
        session.get(Setting, 1).time_zone = "America/Los_Angeles"  # type: ignore[union-attr]
        session.add_all(
            [
                RoleSwitch(
                    role="judging",
                    from_connection_id=connection.id,
                    to_connection_id=None,
                    reason="quota",
                    at="2026-01-02T07:59:59Z",
                ),
                RoleSwitch(
                    role="judging",
                    from_connection_id=connection.id,
                    to_connection_id=None,
                    reason="quota",
                    at="2026-01-02T08:00:00Z",
                ),
            ]
        )
        session.commit()

        assert [item.at for item in connections.switches_today(session, "2026-01-01")] == ["2026-01-02T07:59:59Z"]
