"""Spend confirmation for paid start routes (AC-12)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import AIConnection, Import, RoleBinding, Search, Setting
from arxiv_scrubber.services.estimates import Estimate, needs_confirmation
from arxiv_scrubber.web import confirmation

from .web_helpers import add_working_connection, confirm_dialog, csrf_from, require_confirmation
from .web_helpers import fixed_estimate as _estimate


def test_confirmation_is_needed_for_large_unknown_and_shortfall_spend(signed_in: TestClient) -> None:
    from types import SimpleNamespace

    settings = SimpleNamespace(daily_budget_micros=1_000_000, confirm_threshold_micros=None)
    assert not needs_confirmation(_estimate(high=200_000), settings)
    assert needs_confirmation(_estimate(high=300_000), settings)
    assert needs_confirmation(_estimate(high=200_000, left=100_000), settings)
    assert needs_confirmation(_estimate(high=None, always=True), settings)
    assert not needs_confirmation(_estimate(high=0), settings)


def test_recheck_only_starts_an_unchanged_known_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    shown: list[bool] = []
    monkeypatch.setattr(
        confirmation,
        "spend_confirmation",
        lambda *args, changed=False, **kwargs: shown.append(changed) or object(),
    )
    settings = SimpleNamespace(daily_budget_micros=1_000_000, confirm_threshold_micros=0)

    assert (
        confirmation.confirmation_required(
            object(),
            _estimate(high=100),
            settings,
            "/start",
            confirmed="1",
            confirmed_upper="100",
            confirmed_shortfall="0",
        )
        is None
    )
    assert (
        confirmation.confirmation_required(
            object(),
            _estimate(high=101),
            settings,
            "/start",
            confirmed="1",
            confirmed_upper="100",
            confirmed_shortfall="0",
        )
        is not None
    )
    assert (
        confirmation.confirmation_required(
            object(),
            _estimate(high=None, always=True),
            settings,
            "/start",
            confirmed="1",
            confirmed_upper="100",
            confirmed_shortfall="0",
        )
        is not None
    )
    assert (
        confirmation.confirmation_required(
            object(),
            _estimate(high=100),
            settings,
            "/start",
            confirmed="1",
            confirmed_upper="",
            confirmed_shortfall="0",
        )
        is not None
    )
    assert shown == [True, True, False]


def test_paid_import_returns_confirmation_without_starting(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        connection = AIConnection(
            kind="api",
            preset="openai",
            label="OpenAI",
            api_key="key",
            cost_class="priced",
            status="working",
            created_at="2026-12-17T00:00:00Z",
        )
        session.add(connection)
        session.flush()
        session.add(RoleBinding(role="reading", connection_id=connection.id, model="gpt-5-mini", evaluated=1))
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.confirm_threshold_micros = 0

    response = signed_in.post(
        "/imports", data={"csrf_token": csrf_from(signed_in, "/imports/new"), "arxiv_ids": "2611.01234"}
    )

    assert response.status_code == 200
    assert 'id="spend-confirmation"' in response.text
    assert 'name="confirmed" value="1"' in response.text
    assert 'name="confirmed_upper"' in response.text


_ROUTES = {
    "import": ("/imports", "/imports/new", {"arxiv_ids": "2611.01234"}, Import),
    "search": ("/search", "/search", {"period_start": "2026-12-14", "period_end": "2026-12-16"}, Search),
}


def _post_confirmed(
    client: TestClient,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    fresh: Estimate,
    extra: dict[str, str],
) -> tuple[str, int]:
    path, form_path, data, model = _ROUTES[route]
    module = {"import": "imports", "search": "search"}[route]
    monkeypatch.setattr(f"arxiv_scrubber.web.{module}.estimate", lambda *args, **kwargs: fresh)
    add_working_connection(sessions)
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.confirm_threshold_micros = 0
    token = csrf_from(client, form_path)
    response = client.post(path, data={"csrf_token": token, "confirmed": "1", **data, **extra})
    with sessions() as session:
        started = len(session.query(model).all())
    return response.text, started


@pytest.mark.parametrize("route", ["import", "search"])
def test_confirmed_start_checks_the_fresh_estimate_again(
    route: str,
    signed_in: TestClient,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unchanged, started = _post_confirmed(
        signed_in,
        sessions,
        monkeypatch,
        route,
        _estimate(high=100),
        {"confirmed_upper": "100", "confirmed_shortfall": "0"},
    )
    assert 'id="spend-confirmation"' not in unchanged
    assert started == 1


@pytest.mark.parametrize("route", ["import", "search"])
@pytest.mark.parametrize(
    ("fresh", "extra"),
    [
        (_estimate(high=101), {"confirmed_upper": "100", "confirmed_shortfall": "0"}),
        (_estimate(high=100, left=50), {"confirmed_upper": "100", "confirmed_shortfall": "0"}),
        (_estimate(high=None, always=True), {"confirmed_upper": "100", "confirmed_shortfall": "0"}),
        (_estimate(high=100), {"confirmed_upper": "unknown", "confirmed_shortfall": "0"}),
    ],
    ids=["higher", "new-shortfall", "price-became-unknown", "price-became-known"],
)
def test_confirmed_start_with_a_changed_estimate_asks_again(
    route: str,
    fresh: Estimate,
    extra: dict[str, str],
    signed_in: TestClient,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text, started = _post_confirmed(signed_in, sessions, monkeypatch, route, fresh, extra)
    assert 'id="spend-confirmation"' in text
    assert "The estimate changed since you confirmed" in text
    assert started == 0


@pytest.mark.parametrize("route", ["import", "search"])
@pytest.mark.parametrize("extra", [{}, {"confirmed_upper": ""}, {"confirmed_upper": "-1"}, {"confirmed_upper": "abc"}])
def test_forged_confirmation_without_a_valid_upper_end_asks(
    route: str,
    extra: dict[str, str],
    signed_in: TestClient,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text, started = _post_confirmed(signed_in, sessions, monkeypatch, route, _estimate(high=100), extra)
    assert 'id="spend-confirmation"' in text
    assert started == 0


@pytest.mark.parametrize("route", ["import", "search"])
def test_confirmed_unknown_price_starts_while_it_stays_unknown(
    route: str,
    signed_in: TestClient,
    sessions: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text, started = _post_confirmed(
        signed_in,
        sessions,
        monkeypatch,
        route,
        _estimate(high=None, always=True),
        {"confirmed_upper": "unknown", "confirmed_shortfall": "0"},
    )
    assert 'id="spend-confirmation"' not in text
    assert started == 1


def test_confirming_an_import_goes_to_its_result(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    require_confirmation(sessions)
    asked = signed_in.post(
        "/imports", data={"csrf_token": csrf_from(signed_in, "/imports/new"), "arxiv_ids": "2611.01234"}
    )
    assert 'id="spend-confirmation"' in asked.text

    confirmed = confirm_dialog(signed_in, asked.text, htmx=False)

    assert confirmed.status_code == 303 and confirmed.headers["location"].startswith("/imports/")
    with sessions() as session:
        assert len(session.query(Import).all()) == 1


def test_confirming_a_search_starts_it(
    signed_in: TestClient, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arxiv_scrubber.web.search.estimate", lambda *args, **kwargs: _estimate(high=100))
    require_confirmation(sessions)
    asked = signed_in.post(
        "/search",
        data={"csrf_token": csrf_from(signed_in, "/search"), "period_start": "2026-12-14", "period_end": "2026-12-16"},
    )
    assert 'id="spend-confirmation"' in asked.text

    confirmed = confirm_dialog(signed_in, asked.text, htmx=False)

    assert confirmed.status_code == 303 and confirmed.headers["location"].startswith("/search")
    with sessions() as session:
        assert len(session.query(Search).all()) == 1
