"""Settings page (SCR-11, AC-14): budget and ranking validation; keys and models live on the connections page."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import AIConnection, RoleBinding, Setting, SpendEntry
from arxiv_scrubber.web.settings import mask_key

from .web_helpers import csrf_from

KEY = "sk-secret-key"


def _form(client: TestClient, **overrides: str) -> dict[str, str]:
    data = {
        "csrf_token": csrf_from(client, "/settings"),
        "daily_budget_usd": "3.50",
        "top_n": "25",
        "analysis_threshold": "60",
    }
    return {**data, **overrides}


def _settings(sessions: sessionmaker[Session]) -> Setting:
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        session.expunge(settings)
        return settings


def _set_legacy_provider(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.provider_base_url = "https://api.example.test/v1"
        settings.provider_api_key = KEY


def test_mask_key_shows_first_three_and_last_four() -> None:
    assert mask_key("sk-abcdefghij-a1f3") == "sk-…a1f3"
    assert mask_key("short") == "…"
    assert mask_key(None) == ""


def test_page_has_no_provider_fields_and_links_to_the_connections_page(signed_in: TestClient) -> None:
    response = signed_in.get("/settings")
    assert response.status_code == 200
    assert KEY not in response.text
    for field in ("provider_base_url", "provider_api_key", "model_screen", "model_analyse", "model_extract"):
        assert f'name="{field}"' not in response.text
    assert 'href="/connections"' in response.text
    assert 'name="daily_budget_usd"' in response.text


def test_page_shows_todays_spend_against_budget(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions() as session:
        session.add(
            SpendEntry(
                day=datetime.now(UTC).date().isoformat(),
                stage="screen",
                job_id=None,
                model="m",
                reserved_micros=410000,
                actual_micros=410000,
                status="settled",
                created_at="2026-11-29T00:00:00Z",
                settled_at="2026-11-29T00:00:01Z",
            )
        )
        session.commit()
    assert "today 0.41 of 2.00 USD" in signed_in.get("/settings").text


def test_free_only_connections_show_request_count_in_the_budget_hint(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        connection = AIConnection(
            kind="api",
            preset="openrouter_free",
            label="Free key",
            base_url=None,
            api_key="key",
            cost_class="free",
            status="working",
            last_error=None,
            tested_at=None,
            created_at="2026-11-29T00:00:00Z",
        )
        session.add(connection)
        session.flush()
        session.add(RoleBinding(role="judging", connection_id=connection.id, model="m", evaluated=1))
        session.add(
            SpendEntry(
                day=datetime.now(UTC).date().isoformat(),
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

    text = signed_in.get("/settings").text

    assert "Free: 1 request today." in text
    assert "today 0.00 of 2.00 USD" not in text


def test_save_stores_budget_and_thresholds_and_leaves_the_connection_alone(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _set_legacy_provider(sessions)
    before = _settings(sessions)
    response = signed_in.post("/settings", data=_form(signed_in))
    assert response.status_code == 200
    assert "Settings saved." in response.text
    assert KEY not in response.text
    settings = _settings(sessions)
    assert settings.daily_budget_micros == 3_500_000
    assert (settings.top_n, settings.analysis_threshold) == (25, 60)
    assert settings.provider_api_key == before.provider_api_key == KEY


def test_posted_provider_fields_are_ignored(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _set_legacy_provider(sessions)
    response = signed_in.post(
        "/settings", data=_form(signed_in, provider_base_url="https://evil.test/v1", provider_api_key="sk-other-9999")
    )
    assert response.status_code == 200
    assert "sk-other-9999" not in response.text
    settings = _settings(sessions)
    assert settings.provider_base_url == "https://api.example.test/v1"
    assert settings.provider_api_key == KEY


def test_invalid_values_return_422_and_save_nothing(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    before = _settings(sessions)
    bad = {
        "daily_budget_usd": "-1",
        "top_n": "501",
        "analysis_threshold": "101",
    }
    response = signed_in.post("/settings", data=_form(signed_in, **bad))
    assert response.status_code == 422
    for field in bad:
        assert f'id="{field}-error"' in response.text
    after = _settings(sessions)
    assert after.daily_budget_micros == before.daily_budget_micros
    assert after.updated_at == before.updated_at


def test_budget_must_be_a_finite_number(signed_in: TestClient) -> None:
    for value in ("abc", "", "NaN", "Infinity", "-0.01"):
        response = signed_in.post("/settings", data=_form(signed_in, daily_budget_usd=value))
        assert response.status_code == 422, value
    assert signed_in.post("/settings", data=_form(signed_in, daily_budget_usd="0")).status_code == 200


def test_numbers_must_be_whole(signed_in: TestClient) -> None:
    assert signed_in.post("/settings", data=_form(signed_in, top_n="1.5")).status_code == 422
    assert signed_in.post("/settings", data=_form(signed_in, analysis_threshold="x")).status_code == 422
    assert signed_in.post("/settings", data=_form(signed_in, top_n="0", analysis_threshold="100")).status_code == 200


def test_save_requires_csrf_token(signed_in: TestClient) -> None:
    data = _form(signed_in)
    data["csrf_token"] = "wrong"  # noqa: S105
    assert signed_in.post("/settings", data=data).status_code == 403


def test_visitor_is_redirected(client: TestClient) -> None:
    assert client.get("/settings").status_code == 303
    assert client.post("/settings", data={}).status_code == 303


def test_explanations_checkbox_is_unchecked_by_default_and_saves_both_ways(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    page = signed_in.get("/settings").text
    assert 'name="explanations_follow_ui"' in page and "Write explanations in my language" in page
    assert "checked" not in page.split('name="explanations_follow_ui"')[1].split(">")[0]
    on = signed_in.post("/settings", data=_form(signed_in, explanations_follow_ui="on"))
    assert on.status_code == 200 and _settings(sessions).explanations_follow_ui == 1
    assert "checked" in on.text.split('name="explanations_follow_ui"')[1].split(">")[0]
    assert signed_in.post("/settings", data=_form(signed_in)).status_code == 200
    assert _settings(sessions).explanations_follow_ui == 0
