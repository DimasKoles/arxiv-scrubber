"""Connection wizard and roles page tests (AC-01, AC-02, AC-04, AC-06, AC-08, AC-15) with recorded provider fakes."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from html.parser import HTMLParser

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME
from arxiv_scrubber.adapters.store.models import Action, AIConnection, RoleBackup, RoleBinding, SpendEntry
from arxiv_scrubber.cli_runner.client import DeviceCode
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.web.connections import CARD_ORDER, cli_runner_client, provider_client

from .web_helpers import csrf_from

KEY = "sk-wizard-key-1234"
HAIKU = "anthropic/claude-haiku-5.5"
TERRA = "openai/gpt-6.1-terra"
RAW = "raw-provider-text-that-must-not-show"


class _FormNesting(HTMLParser):
    """Record whether a rendered page contains invalid nested forms."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.nested = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "form":
            self.nested |= self.depth > 0
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "form":
            self.depth -= 1


def _provider(
    models: list[dict[str, object]] | None = None,
    chat: Callable[[httpx.Request], httpx.Response] | None = None,
    list_status: int = 200,
) -> httpx.Client:
    listed = (
        models
        if models is not None
        else [
            {"id": HAIKU, "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
            {"id": TERRA, "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(list_status, json={"data": listed}, text=RAW if list_status != 200 else None)
        if chat is not None:
            return chat(request)
        reply = {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 3},
        }
        return httpx.Response(200, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handler))


def _use(client: TestClient, provider: httpx.Client) -> None:
    client.app.dependency_overrides[provider_client] = lambda: provider  # type: ignore[attr-defined]


def _add(client: TestClient, preset: str = "openrouter", **fields: str) -> httpx.Response:
    data = {"csrf_token": csrf_from(client, "/connections"), "preset": preset, "label": "", "api_key": KEY, **fields}
    return client.post("/connections", data=data)


def _connections(sessions: sessionmaker[Session]) -> list[AIConnection]:
    with sessions() as session:
        rows = list(session.scalars(select(AIConnection).order_by(AIConnection.id)))
        session.expunge_all()
        return rows


def test_connection_options_are_whole_card_select_actions(signed_in: TestClient) -> None:
    response = signed_in.get("/connections")

    assert response.status_code == 200
    assert 'class="connection-option"' in response.text
    assert response.text.count('#connection-dialog"') == 6
    assert "Show the steps" not in response.text
    assert ">Select</span>" in response.text


def test_connection_dialog_uses_cancel_for_the_secondary_action(signed_in: TestClient) -> None:
    response = signed_in.get("/connections/new/gemini")

    assert response.status_code == 200
    assert 'id="connection-dialog"' in response.text
    assert 'id="popup-title" tabindex="-1"' in response.text
    assert ">Cancel</button>" in response.text
    assert ">Close</button>" not in response.text


def test_add_connection_waits_for_a_brief_worker_write_lock(signed_in: TestClient, config: AppConfig) -> None:
    """A worker write on the shared SQLite file does not turn a save into a 500."""
    database_path = config.data_dir / DATABASE_FILENAME
    worker_engine = create_engine(f"sqlite:///{database_path}")
    worker_sessions = sessionmaker(worker_engine)
    lock_held = threading.Event()

    def hold_write_lock() -> None:
        with worker_sessions() as worker_session:
            worker_session.execute(text("BEGIN IMMEDIATE"))
            lock_held.set()
            time.sleep(0.1)
            worker_session.rollback()

    worker = threading.Thread(target=hold_write_lock)
    worker.start()
    assert lock_held.wait(timeout=1)
    try:
        _use(signed_in, _provider())
        response = _add(signed_in)
    finally:
        worker.join(timeout=1)
        worker_engine.dispose()

    assert not worker.is_alive()
    assert response.status_code == 200
    assert "It works." in response.text


def test_add_connection_returns_a_retry_message_when_the_database_lock_times_out(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exhausted SQLite busy timeout stays a recoverable form error."""
    from arxiv_scrubber.services import connections as service

    def locked(*_: object, **__: object) -> AIConnection:
        raise OperationalError("INSERT", {}, Exception("database is locked"))

    monkeypatch.setattr(service, "create", locked)

    response = _add(signed_in)

    assert response.status_code == 503
    assert "The database is busy. Please try again." in response.text


def test_add_connection_returns_a_retry_message_when_post_create_commit_is_locked(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock after the initial save remains a recoverable form error."""
    from arxiv_scrubber.services import connections as service

    def locked(*_: object, **__: object) -> None:
        raise OperationalError("COMMIT", {}, Exception("database is locked"))

    monkeypatch.setattr(service, "bind_defaults", locked)
    _use(signed_in, _provider())

    response = _add(signed_in)

    assert response.status_code == 503
    assert "The database is busy. Please try again." in response.text


def _bindings(sessions: sessionmaker[Session]) -> dict[str, tuple[int, str, int]]:
    with sessions() as session:
        return {b.role: (b.connection_id, b.model, b.evaluated) for b in session.scalars(select(RoleBinding))}


def test_cards_are_listed_in_order_with_the_free_gemini_key_recommended(signed_in: TestClient) -> None:
    text = signed_in.get("/connections").text

    positions = [
        text.index(title)
        for title in (
            "Free Gemini key",
            "OpenRouter key",
            "OpenAI key",
            "Anthropic key",
            "Free models via OpenRouter",
            "Other compatible endpoint",
        )
    ]
    assert positions == sorted(positions)
    assert "recommended, free" in text
    assert "ChatGPT subscription" not in text
    assert 'hx-get="/connections/new/codex_chatgpt"' not in text
    assert text.index("Advanced") < text.index("Other compatible endpoint")
    assert CARD_ORDER[0] == "gemini"
    assert "Step 2 of 4: Model connection" in text
    assert "Free Gemini key" in text


def test_codex_wizard_is_hidden_and_its_routes_are_not_found_without_the_experimental_flag(
    signed_in: TestClient,
) -> None:
    assert signed_in.get("/connections/new/codex_chatgpt").status_code == 404
    assert (
        signed_in.post(
            "/connections/codex/start", data={"csrf_token": csrf_from(signed_in, "/connections")}
        ).status_code
        == 404
    )
    assert signed_in.get("/connections/1/codex-status").status_code == 404


@pytest.fixture
def codex_subscription(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION", "1")


def test_codex_card_is_shown_with_the_experimental_flag(signed_in: TestClient, codex_subscription: None) -> None:
    text = signed_in.get("/connections").text

    assert "ChatGPT subscription" in text
    assert 'hx-get="/connections/new/codex_chatgpt"' in text


class _CliRunner:
    def start_sign_in(self) -> DeviceCode:
        return DeviceCode("https://auth.openai.example/device", "ABCD-EFGH")

    def signed_in(self) -> bool:
        return True

    def run(self, *, model: str, system: str, user: str, schema: dict[str, object]) -> str:
        assert model == "gpt-5.6-terra"
        return '{"ok": true}'


class _PollingCliRunner(_CliRunner):
    def __init__(self) -> None:
        self.statuses = iter((False, True))

    def signed_in(self) -> bool:
        return next(self.statuses)


class _ExpiredCodeRunner(_CliRunner):
    def signed_in(self) -> bool:
        return False

    def device_code_expired(self) -> bool:
        return True


def test_chatgpt_wizard_uses_device_sign_in_and_tests_the_subscription(
    signed_in: TestClient, sessions: sessionmaker[Session], codex_subscription: None
) -> None:
    signed_in.app.dependency_overrides[cli_runner_client] = _CliRunner  # type: ignore[attr-defined]

    instructions = signed_in.get("/connections/new/codex_chatgpt", headers={"HX-Request": "true"})
    assert "docker compose --profile subscription up -d --build" in instructions.text
    assert "device-code sign-in in its security settings" in instructions.text
    assert "Experimental: the Codex tool could read the saved sign-in file." in instructions.text
    assert "ARXI-158" not in instructions.text
    started = signed_in.post("/connections/codex/start", data={"csrf_token": csrf_from(signed_in, "/connections")})
    assert "ABCD-EFGH" in started.text and "auth.openai.example/device" in started.text
    connection = _connections(sessions)[0]

    complete = signed_in.get(f"/connections/{connection.id}/codex-status")
    assert "It works. The model gpt-5.6-terra answered." in complete.text
    assert _bindings(sessions) == {
        "reading": (connection.id, "gpt-5.6-terra", 0),
        "judging": (connection.id, "gpt-5.6-terra", 0),
    }


def test_chatgpt_wizard_keeps_the_device_code_visible_until_the_runner_reports_signed_in(
    signed_in: TestClient, sessions: sessionmaker[Session], codex_subscription: None
) -> None:
    runner = _PollingCliRunner()
    signed_in.app.dependency_overrides[cli_runner_client] = lambda: runner  # type: ignore[attr-defined]

    started = signed_in.post("/connections/codex/start", data={"csrf_token": csrf_from(signed_in, "/connections")})
    [connection] = _connections(sessions)

    assert f"/connections/{connection.id}/codex-status?device_url=" in started.text
    waiting = signed_in.get(
        f"/connections/{connection.id}/codex-status",
        params={"device_url": "https://auth.openai.example/device", "device_code": "ABCD-EFGH"},
    )
    assert "ABCD-EFGH" in waiting.text
    assert f"/connections/{connection.id}/codex-status?" in waiting.text

    complete = signed_in.get(
        f"/connections/{connection.id}/codex-status",
        params={"device_url": "https://auth.openai.example/device", "device_code": "ABCD-EFGH"},
    )
    assert "It works. The model gpt-5.6-terra answered." in complete.text


def test_chatgpt_wizard_tells_the_researcher_to_start_again_when_the_device_code_expires(
    signed_in: TestClient, sessions: sessionmaker[Session], codex_subscription: None
) -> None:
    signed_in.app.dependency_overrides[cli_runner_client] = _ExpiredCodeRunner  # type: ignore[attr-defined]

    started = signed_in.post("/connections/codex/start", data={"csrf_token": csrf_from(signed_in, "/connections")})
    [connection] = _connections(sessions)
    expired = signed_in.get(
        f"/connections/{connection.id}/codex-status",
        params={"device_url": "https://auth.openai.example/device", "device_code": "ABCD-EFGH"},
    )

    assert "ABCD-EFGH" in started.text
    assert "sign-in code expired" in expired.text
    assert "Start ChatGPT sign-in" in expired.text


def test_chatgpt_reauthentication_reuses_the_existing_connection_and_resumes_its_roles(
    signed_in: TestClient, sessions: sessionmaker[Session], codex_subscription: None
) -> None:
    signed_in.app.dependency_overrides[cli_runner_client] = _CliRunner  # type: ignore[attr-defined]

    first = signed_in.post("/connections/codex/start", data={"csrf_token": csrf_from(signed_in, "/connections")})
    [connection] = _connections(sessions)
    signed_in.get(f"/connections/{connection.id}/codex-status")
    again = signed_in.post("/connections/codex/start", data={"csrf_token": csrf_from(signed_in, "/connections")})

    assert "ABCD-EFGH" in first.text and "ABCD-EFGH" in again.text
    assert [row.id for row in _connections(sessions)] == [connection.id]
    assert _bindings(sessions)["judging"][0] == connection.id


def test_chatgpt_connection_can_be_retested_from_its_saved_connection(
    signed_in: TestClient, sessions: sessionmaker[Session], codex_subscription: None
) -> None:
    signed_in.app.dependency_overrides[cli_runner_client] = _CliRunner  # type: ignore[attr-defined]
    signed_in.post("/connections/codex/start", data={"csrf_token": csrf_from(signed_in, "/connections")})
    [connection] = _connections(sessions)

    response = signed_in.post(
        f"/connections/{connection.id}/test",
        data={"csrf_token": csrf_from(signed_in, "/connections")},
        headers={"HX-Request": "true"},
    )

    assert "It works. The model gpt-5.6-terra answered." in response.text


@pytest.mark.parametrize(
    ("preset", "link", "fragments"),
    [
        (
            "gemini",
            "https://aistudio.google.com/apikey",
            ["Free key", "daily budget as a safety cap", "per minute and per day", "may keep what is sent"],
        ),
        ("openrouter", "https://openrouter.ai/settings/keys", ["per call", "credit balance", "model’s provider"]),
        ("openai", "https://platform.openai.com/api-keys", ["per call", "rate limits", "not used for training"]),
        ("anthropic", "https://console.anthropic.com/settings/keys", ["per call", "credit", "not used for training"]),
        ("openrouter_free", "https://openrouter.ai/settings/keys", ["Free.", "per-minute", "keep and train"]),
        ("compatible", None, ["Depends on the service", "Whatever the service sets", "check its policy"]),
    ],
)
def test_each_card_opens_numbered_steps_with_key_link_cost_limits_and_data_policy(
    signed_in: TestClient, preset: str, link: str | None, fragments: list[str]
) -> None:
    response = signed_in.get(f"/connections/new/{preset}", headers={"HX-Request": "true"})

    text = response.text
    assert response.status_code == 200
    assert "<html" not in text  # a pop-up fragment, not a page
    assert '<ol class="steps">' in text and "<li>" in text
    if link:
        assert f'href="{link}"' in text
    for fragment in fragments:
        assert fragment in text
    assert "Cost" in text and "Limits" in text and "Your data" in text
    assert 'name="api_key"' in text and ">Test<" in text
    assert "data-submit-progress" in text and "disabled = true" in text
    assert '<progress aria-label="Test"></progress>' in text
    assert ('name="base_url"' in text) == (preset == "compatible")


def test_a_card_is_also_a_plain_page_without_htmx(signed_in: TestClient) -> None:
    response = signed_in.get("/connections/new/gemini")
    assert response.status_code == 200
    assert "<html" in response.text and "Free Gemini key" in response.text
    assert signed_in.get("/connections/new/nope").status_code == 404


def test_free_options_show_gemini_first_and_the_router_as_fallback_with_a_notice(signed_in: TestClient) -> None:
    text = signed_in.get("/connections").text
    assert text.index("Free Gemini key") < text.index("Free models via OpenRouter")

    router = signed_in.get("/connections/new/openrouter_free", headers={"HX-Request": "true"}).text
    assert "changes from request to request" in router
    assert "not suitable for reliable judging" in router
    assert "may also keep or train on what is sent" in router
    gemini = signed_in.get("/connections/new/gemini", headers={"HX-Request": "true"}).text
    assert "changes from request to request" not in gemini


def test_subscription_line_explains_the_terms_and_offers_no_gemini_or_claude_card(
    signed_in: TestClient, codex_subscription: None
) -> None:
    text = signed_in.get("/connections").text
    assert "Why not my Gemini or Claude subscription?" in text
    assert "terms do not allow" in text and "account blocked" in text
    assert 'hx-get="/connections/new/gemini"' in text and 'hx-get="/connections/new/anthropic"' in text
    assert "Gemini subscription" not in text.replace("my Gemini or Claude subscription", "")
    assert "Claude subscription" not in text.replace("my Gemini or Claude subscription", "")


def test_a_working_test_says_which_model_answered_what_it_costs_and_binds_the_defaults(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())

    response = _add(signed_in, label="My router")

    assert response.status_code == 200
    assert "It works." in response.text and f"The model {HAIKU} answered." in response.text
    assert "Calls cost money" in response.text
    assert "Step 1 of 4: Research profile" in response.text
    assert KEY not in response.text
    [connection] = _connections(sessions)
    assert (connection.label, connection.status, connection.cost_class) == ("My router", "working", "priced")
    assert _bindings(sessions) == {"reading": (connection.id, HAIKU, 1), "judging": (connection.id, TERRA, 1)}


def test_successful_htmx_check_refreshes_the_connection_list(signed_in: TestClient) -> None:
    _use(signed_in, _provider())

    response = signed_in.post(
        "/connections",
        data={"csrf_token": csrf_from(signed_in, "/connections"), "preset": "openrouter", "label": "", "api_key": KEY},
        headers={"HX-Request": "true"},
    )

    assert response.headers["HX-Trigger"] == "connections-changed"
    assert 'hx-get="/connections/list"' in signed_in.get("/connections").text


def test_a_free_connection_is_reported_as_free(signed_in: TestClient) -> None:
    free = [{"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}}]
    _use(signed_in, _provider(models=free))

    text = _add(signed_in, "openrouter_free").text

    assert "Calls through this connection are free." in text


def test_connection_list_shows_the_request_count_for_a_free_connection(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        connection = AIConnection(
            kind="api",
            preset="openrouter_free",
            label="Free key",
            base_url=None,
            api_key=KEY,
            cost_class="free",
            status="working",
            last_error=None,
            tested_at=None,
            created_at="2026-11-29T00:00:00Z",
        )
        session.add(connection)
        session.flush()
        session.add(
            SpendEntry(
                day="2026-11-29",
                stage="screen",
                job_id=None,
                connection_id=connection.id,
                model="m",
                cost_class="free",
                reserved_micros=0,
                actual_micros=0,
                status="settled",
                created_at="2026-11-29T00:00:00Z",
                settled_at="2026-11-29T00:00:01Z",
            )
        )

    assert "free · 1 request" in signed_in.get("/connections").text


def test_the_gemini_key_is_counted_as_a_safety_cap(signed_in: TestClient) -> None:
    _use(signed_in, _provider(models=[{"id": "models/gemini-3.8-flash"}]))

    text = _add(signed_in, "gemini").text

    assert "gemini-3.8-flash answered" in text
    assert "daily budget as a safety cap" in text


def test_gemini_dialog_offers_an_optional_model_with_a_notice_explaining_both_choices(signed_in: TestClient) -> None:
    text = signed_in.get("/connections/new/gemini", headers={"HX-Request": "true"}).text

    assert 'name="model"' in text and '<option value="" selected>' in text
    for model in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-2.5-flash"):
        assert f'<option value="{model}">' in text
    assert 'data-field-notice="connection_model"' in text
    assert "If you leave it empty" in text and "reading and judging" in text
    assert 'name="model"' not in signed_in.get("/connections/new/openrouter", headers={"HX-Request": "true"}).text


def test_gemini_chosen_model_is_tested_and_bound_to_both_roles(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    listed = [{"id": f"models/gemini-{version}-flash"} for version in ("3.8", "3.6", "2.5")]
    _use(signed_in, _provider(models=listed))

    text = _add(signed_in, "gemini", model="gemini-2.5-flash").text

    assert "gemini-2.5-flash answered" in text
    assert '<option value="gemini-2.5-flash" selected>' in text
    connection = _connections(sessions)[0]
    assert _bindings(sessions) == {
        "reading": (connection.id, "gemini-2.5-flash", 0),
        "judging": (connection.id, "gemini-2.5-flash", 0),
    }


def test_gemini_retest_keeps_the_chosen_model(signed_in: TestClient) -> None:
    _use(signed_in, _provider(models=[{"id": "models/gemini-3.6-flash"}], chat=lambda _: httpx.Response(404)))

    text = _add(signed_in, "gemini", model="gemini-3.6-flash").text

    assert "gemini-3.6-flash is not available for this key (provider status 404)" in text
    assert '<input type="hidden" name="model" value="gemini-3.6-flash">' in text


def test_list_retest_uses_the_reading_role_model_and_renders_inline_failure(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    with sessions.begin() as session:
        binding = session.get(RoleBinding, "reading")
        assert binding is not None
        binding.model = TERRA
    _use(signed_in, _provider(chat=lambda _: httpx.Response(503, text=RAW)))

    response = signed_in.post(
        f"/connections/{connection.id}/test",
        data={"csrf_token": csrf_from(signed_in, "/connections")},
        headers={"HX-Request": "true"},
    )

    assert response.status_code == 200
    assert f'id="connection-result-{connection.id}"' in response.text
    assert "temporarily unavailable (HTTP 503)" in response.text
    assert "The connection remains in use." in response.text
    assert TERRA in response.text
    assert 'action="/connections"' not in response.text
    assert _connections(sessions)[0].status == "working"


def test_list_retest_renders_the_actual_5xx_status(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    _use(signed_in, _provider(chat=lambda _: httpx.Response(502, text=RAW)))

    response = signed_in.post(
        f"/connections/{connection.id}/test",
        data={"csrf_token": csrf_from(signed_in, "/connections")},
        headers={"HX-Request": "true"},
    )

    assert response.status_code == 200
    assert "temporarily unavailable (HTTP 502)" in response.text


def test_connection_test_log_shows_safe_steps_and_ledger_totals(signed_in: TestClient) -> None:
    _use(signed_in, _provider())

    text = _add(signed_in).text

    assert "https://openrouter.ai/api/v1/models" in text
    assert "https://openrouter.ai/api/v1/chat/completions" in text
    assert HAIKU in text
    assert "18 / 6" in text  # the reading and the judging model each get one probe
    assert "USD" in text
    assert "ms" in text
    assert KEY not in text


def test_connection_test_log_keeps_failed_http_status(signed_in: TestClient) -> None:
    _use(signed_in, _provider(chat=lambda _: httpx.Response(503, text=RAW)))

    text = _add(signed_in).text

    assert "https://openrouter.ai/api/v1/models" in text
    assert "https://openrouter.ai/api/v1/chat/completions" in text
    assert "HTTP 503" in text
    assert KEY not in text


def test_gemini_rejects_a_model_outside_its_candidates(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _use(signed_in, _provider(models=[{"id": "models/gemini-3.8-flash"}]))

    response = _add(signed_in, "gemini", model="gemini-9-unknown")

    assert response.status_code == 422
    assert _connections(sessions) == []


def test_model_404_names_the_unavailable_model_and_provider_status(signed_in: TestClient) -> None:
    _use(signed_in, _provider(models=[{"id": "models/gemini-3.8-flash"}], chat=lambda _: httpx.Response(404)))

    response = _add(signed_in, "gemini")

    assert "gemini-3.8-flash is not available for this key (provider status 404)" in response.text


def test_gemini_role_choices_are_the_key_listed_priced_models_with_recommended_first(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(
        signed_in,
        _provider(models=[{"id": "gemini-3.6-flash"}, {"id": "gemini-3.8-flash"}, {"id": "unpriced-model"}]),
    )
    _add(signed_in, "gemini")
    [connection] = _connections(sessions)

    page = signed_in.get("/connections/roles").text

    assert page.index('value="gemini-3.8-flash"') < page.index('value="gemini-3.6-flash"')
    assert 'value="unpriced-model"' not in page
    assert page.count('value="gemini-3.8-flash"') == 3
    assert page.count('value="gemini-3.6-flash"') == 3


def test_gemini_role_choices_fall_back_to_the_priced_table_when_listing_fails(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add(
            AIConnection(
                kind="api",
                preset="gemini",
                label="Gemini",
                base_url=None,
                api_key=KEY,
                cost_class="priced",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-12-14T00:00:00Z",
            )
        )
    _use(signed_in, _provider(list_status=401))

    page = signed_in.get("/connections/roles").text

    assert page.index('value="gemini-3.8-flash"') < page.index('value="gemini-3.6-flash"')
    assert 'value="gemini-2.5-flash"' in page


@pytest.mark.parametrize(
    ("provider", "message"),
    [
        (_provider(list_status=401), "did not accept this key"),
        (_provider(chat=lambda _: httpx.Response(402, text=RAW)), "no credit left"),
        (
            _provider(chat=lambda _: httpx.Response(429, text="You exceeded your current quota")),
            "free limit is used up",
        ),
        (
            _provider(models=[{"id": "other/model", "pricing": {"prompt": "1", "completion": "1"}}]),
            "does not offer the model",
        ),
        (_provider(chat=lambda _: httpx.Response(503, text=RAW)), "temporarily unavailable"),
    ],
)
def test_each_failure_is_named_with_a_next_step_and_is_not_saved_as_working(
    signed_in: TestClient, sessions: sessionmaker[Session], provider: httpx.Client, message: str
) -> None:
    _use(signed_in, provider)

    response = _add(signed_in)

    assert response.status_code == 200
    assert message in response.text
    assert RAW not in response.text and KEY not in response.text
    assert "saved as not working" in response.text
    [connection] = _connections(sessions)
    assert connection.status == "failing"
    assert _bindings(sessions) == {}


def test_a_failing_new_connection_leaves_the_working_one_and_its_roles_in_use(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in, label="First")
    before = _bindings(sessions)
    _use(signed_in, _provider(list_status=401))

    text = _add(signed_in, label="Second").text

    assert "did not accept this key" in text
    first, second = _connections(sessions)
    assert (first.status, second.status) == ("working", "failing")
    assert _bindings(sessions) == before


def test_a_failing_connection_can_be_tested_again_and_deleted(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider(list_status=401))
    _add(signed_in)
    [connection] = _connections(sessions)
    _use(signed_in, _provider())
    token = csrf_from(signed_in, "/connections")

    again = signed_in.post(
        f"/connections/{connection.id}/test", data={"csrf_token": token}, headers={"HX-Request": "true"}
    )
    assert "It works." in again.text
    assert _connections(sessions)[0].status == "working"

    refused = signed_in.post(f"/connections/{connection.id}/delete", data={"csrf_token": token})
    assert "is in use" in refused.text
    assert len(_connections(sessions)) == 1


def test_invalid_input_is_explained_without_saving(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    response = _add(signed_in, "compatible", base_url="ftp://nowhere")

    assert response.status_code == 422
    assert "starting with http:// or https://" in response.text
    assert _connections(sessions) == []
    assert _add(signed_in, api_key=" ").status_code == 422


def test_saved_keys_are_shown_masked_only(signed_in: TestClient) -> None:
    _use(signed_in, _provider())
    _add(signed_in)

    page = signed_in.get("/connections").text

    assert KEY not in page
    assert "sk-…1234" in page
    assert KEY not in signed_in.get("/connections/roles").text


def test_visitor_gets_only_the_sign_in_page_for_every_new_route(account: TestClient) -> None:
    for path in ("/connections", "/connections/new/gemini", "/connections/roles", "/connections/roles/reading/model"):
        response = account.get(path)
        assert (response.status_code, response.headers["location"].split("?")[0]) == (303, "/signin"), path
    for path in ("/connections", "/connections/1/test", "/connections/1/delete", "/connections/roles"):
        response = account.post(path, data={"api_key": KEY})
        assert (response.status_code, response.headers["location"].split("?")[0]) == (303, "/signin"), path
    assert account.post("/connections/roles/analysis/remove").status_code == 303


def test_roles_page_without_a_working_connection_explains_it_needs_one(signed_in: TestClient) -> None:
    text = signed_in.get("/connections/roles").text

    assert "need a working connection first" in text
    assert 'href="/connections"' in text
    assert 'name="reading_model"' not in text


def test_roles_page_shows_the_bound_models_prefilled_with_defaults_and_saves_changes(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)

    page = signed_in.get("/connections/roles").text
    assert f'value="{HAIKU}"' in page and f'value="{TERRA}"' in page
    assert "Free models via OpenRouter change from request to request" in page
    assert "not evaluated" not in page
    assert "Analysis decision" not in page

    response = signed_in.post(
        "/connections/roles",
        data={
            "csrf_token": csrf_from(signed_in, "/connections/roles"),
            "reading_connection": str(connection.id),
            "reading_model": "my/cheap-model",
            "judging_connection": str(connection.id),
            "judging_model": TERRA,
        },
    )

    assert response.status_code == 200 and "Model roles saved." in response.text
    assert _bindings(sessions) == {
        "reading": (connection.id, "my/cheap-model", 0),
        "judging": (connection.id, TERRA, 1),
    }
    assert "not evaluated" in response.text


def test_roles_page_shows_paper_questions_as_using_paper_reading_until_bound(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)

    page = signed_in.get("/connections/roles").text

    assert "Paper questions" in page and "Uses paper reading" in page
    assert 'name="answering_use_reading" value="yes" checked' in page and f'value="{HAIKU}"' in page
    assert "Paper questions — Backups" not in page
    assert "answering" not in re.sub(r'(name|id|for|action|hx-\w+)="[^"]*"', "", page)

    # Saving the form with the box ticked leaves paper questions unbound, so they keep following paper reading.
    response = signed_in.post(
        "/connections/roles",
        data={
            "csrf_token": csrf_from(signed_in, "/connections/roles"),
            "reading_connection": str(connection.id),
            "reading_model": "my/cheap-model",
            "judging_connection": str(connection.id),
            "judging_model": TERRA,
            "answering_connection": str(connection.id),
            "answering_model": HAIKU,
            "answering_use_reading": "yes",
        },
    )
    assert response.status_code == 200
    assert set(_bindings(sessions)) == {"reading", "judging"}


def test_roles_page_binds_and_unbinds_paper_questions(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    form = {
        "reading_connection": str(connection.id),
        "reading_model": HAIKU,
        "judging_connection": str(connection.id),
        "judging_model": TERRA,
        "answering_connection": str(connection.id),
        "answering_model": "my/answer-model",
    }

    bound = signed_in.post(
        "/connections/roles", data={"csrf_token": csrf_from(signed_in, "/connections/roles"), **form}
    )

    assert bound.status_code == 200 and _bindings(sessions)["answering"] == (connection.id, "my/answer-model", 0)
    assert "Uses paper reading" not in bound.text and "Paper questions — Backups" in bound.text

    unbound = signed_in.post(
        "/connections/roles",
        data={"csrf_token": csrf_from(signed_in, "/connections/roles"), **form, "answering_use_reading": "yes"},
    )

    assert unbound.status_code == 200 and "answering" not in _bindings(sessions)
    assert "Uses paper reading" in unbound.text


def test_a_rejected_save_keeps_the_paper_questions_row_when_it_asked_to_use_reading(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)

    response = signed_in.post(
        "/connections/roles",
        data={
            "csrf_token": csrf_from(signed_in, "/connections/roles"),
            "reading_connection": "0",
            "reading_model": HAIKU,
            "judging_connection": str(connection.id),
            "judging_model": TERRA,
            "answering_connection": str(connection.id),
            "answering_model": HAIKU,
            "answering_use_reading": "yes",
        },
    )

    assert response.status_code == 422 and "Uses paper reading" in response.text


def test_paper_questions_backups_can_be_added_and_removed(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    token = csrf_from(signed_in, "/connections/roles")

    added = signed_in.post(
        "/connections/roles/answering/backups",
        data={"csrf_token": token, "connection": str(connection.id), "model": "answer-backup"},
    )
    assert added.status_code == 200
    with sessions() as session:
        assert [(b.role, b.model) for b in session.scalars(select(RoleBackup))] == [("answering", "answer-backup")]
    removed = signed_in.post("/connections/roles/answering/backups/1/remove", data={"csrf_token": token})
    assert removed.status_code == 200
    with sessions() as session:
        assert list(session.scalars(select(RoleBackup))) == []
    assert (
        signed_in.get("/connections/roles/answering/model", params={"answering_connection": connection.id}).status_code
        == 200
    )


def test_openrouter_role_choices_use_the_public_text_catalog_without_sending_the_key(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    """The chooser uses a recorded public list and persists the selected exact identifier."""
    public_requests: list[httpx.Request] = []
    models = [
        {
            "id": HAIKU,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        },
        {
            "id": TERRA,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        },
        {
            "id": "acme/reader",
            "name": "Acme <reader>",
            "description": "Text <b>only</b>",
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        },
        {
            "id": "acme/image",
            "name": "Image model",
            "architecture": {"input_modalities": ["image"], "output_modalities": ["image"]},
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            public_requests.append(request)
            return httpx.Response(200, json={"data": models})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    _use(signed_in, httpx.Client(transport=httpx.MockTransport(handler)))
    added = _add(signed_in)
    assert added.status_code == 200 and "It works." in added.text
    [connection] = _connections(sessions)

    page = signed_in.get("/connections/roles").text

    assert "Acme &lt;reader&gt;" in page and "Text &lt;b&gt;only&lt;/b&gt;" in page
    assert "Image model" not in page
    assert "1.0000 USD input / 2.0000 USD output per million tokens" in page
    assert "≈ 0.0120 USD per paper assessment" in page
    assert public_requests[-1].headers.get("authorization") is None

    response = signed_in.post(
        "/connections/roles",
        data={
            "csrf_token": csrf_from(signed_in, "/connections/roles"),
            "reading_connection": str(connection.id),
            "reading_suggested_model": "acme/reader",
            "reading_model": "",
            "judging_connection": str(connection.id),
            "judging_suggested_model": "acme/reader",
            "judging_model": "",
        },
    )

    assert response.status_code == 200
    assert _bindings(sessions)["reading"] == (connection.id, "acme/reader", 0)


def test_model_identifier_rejects_markup_and_keeps_bindings_unchanged(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    before = _bindings(sessions)

    response = signed_in.post(
        "/connections/roles",
        data={
            "csrf_token": csrf_from(signed_in, "/connections/roles"),
            "reading_connection": str(connection.id),
            "reading_model": "<invalid>",
            "judging_connection": str(connection.id),
            "judging_model": TERRA,
        },
    )

    assert response.status_code == 422
    assert _bindings(sessions) == before


def test_roles_page_adds_reorders_and_removes_backups(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    _add(signed_in)
    first, second = _connections(sessions)
    token = csrf_from(signed_in, "/connections/roles")
    added = signed_in.post(
        "/connections/roles/reading/backups",
        data={"csrf_token": token, "connection": str(second.id), "model": "backup-model"},
    )
    assert added.status_code == 200 and "backup-model" in added.text
    moved = signed_in.post("/connections/roles/reading/backups/1/move", data={"csrf_token": token, "direction": "up"})
    assert moved.status_code == 200
    removed = signed_in.post("/connections/roles/reading/backups/1/remove", data={"csrf_token": token})
    assert removed.status_code == 200
    with sessions() as session:
        assert list(session.scalars(select(RoleBackup))) == []


def test_roles_page_has_no_nested_backup_forms(signed_in: TestClient) -> None:
    _use(signed_in, _provider())
    _add(signed_in)

    parser = _FormNesting()
    parser.feed(signed_in.get("/connections/roles").text)

    assert not parser.nested


def test_backup_paid_checkbox_is_only_shown_for_priced_connections(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    with sessions.begin() as session:
        session.get(AIConnection, connection.id).cost_class = "free"  # type: ignore[union-attr]
    assert "Allow paid calls" not in signed_in.get("/connections/roles").text
    with sessions.begin() as session:
        session.get(AIConnection, connection.id).cost_class = "priced"  # type: ignore[union-attr]
    assert "Allow paid calls" in signed_in.get("/connections/roles").text
    with sessions.begin() as session:
        session.get(AIConnection, connection.id).cost_class = None  # type: ignore[union-attr]
    assert "Allow paid calls" in signed_in.get("/connections/roles").text
    added = signed_in.post(
        "/connections/roles/reading/backups",
        data={
            "csrf_token": csrf_from(signed_in, "/connections/roles"),
            "connection": str(connection.id),
            "model": "backup-model",
            "allow_paid": "yes",
        },
    )
    assert added.status_code == 200
    with sessions() as session:
        assert session.scalar(select(RoleBackup.allow_paid)) == 1


def test_connections_page_shows_out_until(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    with sessions.begin() as session:
        session.scalar(select(AIConnection)).unavailable_until = "9999-12-31T12:34:00Z"  # type: ignore[union-attr]
    assert "Out until 12:34" in signed_in.get("/connections").text


def test_connections_page_shows_sign_in_again_for_a_signed_out_connection(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    with sessions.begin() as session:
        session.scalar(select(AIConnection)).unavailable_until = "9999-12-31T00:00:00Z"  # type: ignore[union-attr]

    page = signed_in.get("/connections").text

    assert "Sign in again" in page
    assert "Out until 00:00" not in page


def test_defaults_of_a_not_evaluated_preset_carry_the_tag_and_follow_the_chosen_connection(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider(models=[{"id": "models/gemini-3.8-flash"}]))
    _add(signed_in, "gemini")
    [connection] = _connections(sessions)

    page = signed_in.get("/connections/roles").text
    assert page.count('value="gemini-3.8-flash"') == 3  # reading, judging and the unbound paper questions row
    assert page.count("not evaluated") == 3
    assert _bindings(sessions)["judging"] == (connection.id, "gemini-3.8-flash", 0)

    fragment = signed_in.get(f"/connections/roles/judging/model?judging_connection={connection.id}")
    assert 'value="gemini-3.8-flash"' in fragment.text and "not evaluated" in fragment.text


def test_roles_cannot_be_bound_to_a_failing_connection_or_an_empty_model(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    _use(signed_in, _provider(list_status=401))
    _add(signed_in)
    working, failing = _connections(sessions)
    before = _bindings(sessions)
    data = {
        "csrf_token": csrf_from(signed_in, "/connections/roles"),
        "reading_connection": str(failing.id),
        "reading_model": "m",
        "judging_connection": str(working.id),
        "judging_model": " ",
    }

    response = signed_in.post("/connections/roles", data=data)

    assert response.status_code == 422
    assert 'id="reading-error"' in response.text and 'id="judging-error"' in response.text
    assert _bindings(sessions) == before


def test_roles_show_a_failing_connection_as_a_disabled_explained_option(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in, label="Working")
    _use(signed_in, _provider(list_status=401))
    _add(signed_in, label="Failing")
    _, failing = _connections(sessions)

    page = signed_in.get("/connections/roles").text

    assert f'<option value="{failing.id}" disabled>Failing' in page
    assert "not working — check the connection" in page


def test_the_analysis_row_appears_only_when_kept_and_can_be_removed(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    with sessions.begin() as session:
        session.add(
            RoleBinding(role="judging_analysis", connection_id=connection.id, model="old-analysis", evaluated=0)
        )

    page = signed_in.get("/connections/roles").text
    assert "Analysis decision" in page and 'value="old-analysis"' in page
    assert "Use the judging model" in page

    removed = signed_in.post(
        "/connections/roles/analysis/remove", data={"csrf_token": csrf_from(signed_in, "/connections/roles")}
    )

    assert removed.status_code == 200 and "Analysis decision" not in removed.text
    assert set(_bindings(sessions)) == {"reading", "judging"}


def test_mutating_routes_require_the_csrf_token(signed_in: TestClient) -> None:
    for path in (
        "/connections",
        "/connections/roles",
        "/connections/1/test",
        "/connections/1/use-for-roles",
        "/connections/1/add-as-backup",
        "/connections/roles/analysis/remove",
    ):
        assert signed_in.post(path, data={"csrf_token": "wrong"}).status_code == 403, path


def test_new_safe_connection_can_replace_roles_or_be_added_as_idempotent_backup(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    free = [{"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}}]
    _use(signed_in, _provider(free))
    _add(signed_in, "openrouter_free", label="First free key")
    _add(signed_in, "openrouter_free", label="Second free key")
    first, second = _connections(sessions)
    token = csrf_from(signed_in, "/connections")

    roles = signed_in.post(f"/connections/{second.id}/use-for-roles", data={"csrf_token": token})
    first_backup = signed_in.post(f"/connections/{first.id}/add-as-backup", data={"csrf_token": token})
    repeat_backup = signed_in.post(f"/connections/{first.id}/add-as-backup", data={"csrf_token": token})

    assert (roles.status_code, first_backup.status_code, repeat_backup.status_code) == (303, 303, 303)
    assert {role: value[0] for role, value in _bindings(sessions).items()} == {
        "reading": second.id,
        "judging": second.id,
    }
    with sessions() as session:
        backups = list(session.scalars(select(RoleBackup).order_by(RoleBackup.role, RoleBackup.position)))
    assert [(backup.role, backup.connection_id) for backup in backups] == [("judging", first.id), ("reading", first.id)]


def test_one_click_role_actions_reject_priced_connections(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in, "openrouter")
    [connection] = _connections(sessions)
    with sessions.begin() as session:
        session.get(AIConnection, connection.id).cost_class = "priced"  # type: ignore[union-attr]
    token = csrf_from(signed_in, "/connections")

    assert signed_in.post(f"/connections/{connection.id}/use-for-roles", data={"csrf_token": token}).status_code == 422
    assert signed_in.post(f"/connections/{connection.id}/add-as-backup", data={"csrf_token": token}).status_code == 422


def test_a_compatible_endpoint_binds_its_tested_model_to_both_roles_as_not_evaluated(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider(models=[{"id": "available-model", "pricing": {"prompt": "0", "completion": "0"}}]))

    _add(signed_in, "compatible", base_url="https://llm.example.com/v1")

    [connection] = _connections(sessions)
    assert connection.status == "working"
    assert _bindings(sessions) == {
        "reading": (connection.id, "available-model", 0),
        "judging": (connection.id, "available-model", 0),
    }
    page = signed_in.get("/connections/roles").text
    assert page.count('value="available-model"') == 2 and page.count("not evaluated") == 2


def test_an_invalid_role_row_saves_none_of_the_roles(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    before = _bindings(sessions)

    response = signed_in.post(
        "/connections/roles",
        data={
            "csrf_token": csrf_from(signed_in, "/connections/roles"),
            "reading_connection": str(connection.id),
            "reading_model": "changed/reading-model",
            "judging_connection": str(connection.id),
            "judging_model": "x" * 201,
        },
    )

    assert response.status_code == 422
    assert _bindings(sessions) == before


def test_dialog_retest_returns_the_dialog_with_the_test_log(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider(list_status=401))
    _add(signed_in)
    [connection] = _connections(sessions)
    _use(signed_in, _provider())

    response = signed_in.post(
        f"/connections/{connection.id}/test",
        data={"csrf_token": csrf_from(signed_in, "/connections"), "source": "dialog"},
        headers={"HX-Request": "true"},
    )

    assert response.status_code == 200
    assert "It works." in response.text
    assert 'id="test-result"' in response.text
    assert "https://openrouter.ai/api/v1/models" in response.text
    assert 'id="connections-list"' not in response.text
    assert _connections(sessions)[0].status == "working"


def test_list_retest_returns_the_list_and_a_plain_post_redirects(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _use(signed_in, _provider())
    _add(signed_in)
    [connection] = _connections(sessions)
    data = {"csrf_token": csrf_from(signed_in, "/connections")}

    fragment = signed_in.post(f"/connections/{connection.id}/test", data=data, headers={"HX-Request": "true"})
    plain = signed_in.post(f"/connections/{connection.id}/test", data=data, follow_redirects=False)

    assert fragment.status_code == 200
    assert fragment.text.count('id="connections-list"') == 1
    assert 'id="test-result"' not in fragment.text
    with sessions() as session:
        action_id = session.scalars(
            select(Action.id).where(Action.kind == "connection_test").order_by(Action.id)
        ).first()
    assert f'<a href="/actions/{action_id}">Show summary</a>' in fragment.text
    assert plain.status_code == 303
    assert plain.headers["location"] == "/connections"
