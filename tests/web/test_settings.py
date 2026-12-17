"""Settings page (SCR-11, AC-14): budget validation; keys and models live on the connections page."""

from __future__ import annotations

import io
from datetime import UTC, datetime

import pytest
from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from babel.support import Translations
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import AIConnection, RoleBinding, Setting, SpendEntry
from arxiv_scrubber.web import templating
from arxiv_scrubber.web.settings import mask_key
from scripts.i18n import LOCALES

from .web_helpers import csrf_from

KEY = "sk-secret-key"


def _compiled_translations(language: str) -> Translations:
    """Compile a checked-in catalog so this test does not rely on ignored .mo files."""
    with (LOCALES / language / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale=language)
    buffer = io.BytesIO()
    write_mo(buffer, catalog)
    buffer.seek(0)
    return Translations(buffer)


def _form(client: TestClient, **overrides: str) -> dict[str, str]:
    data = {
        "csrf_token": csrf_from(client, "/settings"),
        "daily_budget_usd": "3.50",
        "question_limit_usd": "0.20",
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


def test_page_has_no_provider_fields_and_links_to_other_settings(signed_in: TestClient) -> None:
    response = signed_in.get("/settings")
    assert response.status_code == 200
    assert KEY not in response.text
    for field in (
        "provider_base_url",
        "provider_api_key",
        "model_screen",
        "model_analyse",
        "model_extract",
        "top_n",
        "analysis_threshold",
    ):
        assert f'name="{field}"' not in response.text
    for path in ("/profile", "/schedule", "/connections", "/connections/roles"):
        assert f'href="{path}"' in response.text
    assert 'name="daily_budget_usd"' in response.text


@pytest.mark.parametrize(
    ("language", "heading", "description"),
    [
        ("en", "Other settings", "Interests, categories, and ranking settings."),
        ("ru", "Другие настройки", "Интересы, категории и настройки ранжирования."),
        ("uk", "Інші налаштування", "Інтереси, категорії та налаштування ранжування."),
    ],
)
def test_other_settings_are_translated(
    signed_in: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    heading: str,
    description: str,
) -> None:
    translations = _compiled_translations(language)
    monkeypatch.setattr(templating, "get_translations", lambda _: translations)

    response = signed_in.get("/settings", cookies={"lang": language})

    assert heading in response.text
    assert description in response.text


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


def test_budget_meter_has_a_formatted_accessible_value_outside_the_heading(signed_in: TestClient) -> None:
    page = signed_in.get("/settings").text

    assert "<h1>Settings</h1>" in page
    assert "<meter" in page and 'aria-valuetext="today 0.00 of 2.00 USD"' in page


def test_page_shows_todays_paper_question_spend_against_limit(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions() as session:
        session.add_all(
            [
                SpendEntry(
                    day=datetime.now(UTC).date().isoformat(),
                    stage="answer",
                    job_id=None,
                    model="m",
                    reserved_micros=230000,
                    actual_micros=230000,
                    status="settled",
                    created_at="2026-11-29T00:00:00Z",
                    settled_at="2026-11-29T00:00:01Z",
                ),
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
                ),
            ]
        )
        session.commit()

    page = signed_in.get("/settings").text

    assert 'name="question_limit_usd"' in page
    assert "Paper questions today: 0.23 of 0.20 USD" in page


def test_budget_hint_uses_the_shared_locale_number_formatter(signed_in: TestClient) -> None:
    signed_in.cookies.set("lang", "ru")

    text = signed_in.get("/settings").text

    assert "0,00" in text
    assert "2,00" in text


def test_budget_hint_keeps_nonzero_micro_spend_visible(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        session.add(
            SpendEntry(
                day=datetime.now(UTC).date().isoformat(),
                stage="answer",
                job_id=None,
                model="m",
                reserved_micros=2118,
                actual_micros=2118,
                status="settled",
                created_at="2026-11-29T00:00:00Z",
                settled_at="2026-11-29T00:00:01Z",
            )
        )

    assert "Paper questions today: 0.0021 of 0.20 USD" in signed_in.get("/settings").text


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


def test_save_stores_budget_and_leaves_ignored_fields_unchanged(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _set_legacy_provider(sessions)
    before = _settings(sessions)
    response = signed_in.post("/settings", data=_form(signed_in, top_n="25", analysis_threshold="60"))
    assert response.status_code == 200
    assert "Settings saved." in response.text
    assert KEY not in response.text
    settings = _settings(sessions)
    assert settings.daily_budget_micros == 3_500_000
    assert settings.question_limit_micros == 200_000
    assert (settings.top_n, settings.analysis_threshold) == (before.top_n, before.analysis_threshold)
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


def test_invalid_budget_returns_422_and_saves_nothing(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    before = _settings(sessions)
    bad = {
        "daily_budget_usd": "-1",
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


def test_question_limit_must_be_a_number_from_zero_to_the_daily_budget(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    for value in ("-0.01", "abc", "3.51"):
        response = signed_in.post("/settings", data=_form(signed_in, question_limit_usd=value))
        assert response.status_code == 422, value
        assert 'id="question_limit_usd-error"' in response.text

    response = signed_in.post("/settings", data=_form(signed_in, question_limit_usd="3.50"))

    assert response.status_code == 200
    assert _settings(sessions).question_limit_micros == 3_500_000


def test_lowering_budget_below_an_unchanged_question_limit_is_allowed(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    assert signed_in.post("/settings", data=_form(signed_in, question_limit_usd="1.00")).status_code == 200

    response = signed_in.post("/settings", data=_form(signed_in, daily_budget_usd="0.50", question_limit_usd="1.00"))

    assert response.status_code == 200
    settings = _settings(sessions)
    assert (settings.daily_budget_micros, settings.question_limit_micros) == (500_000, 1_000_000)


def test_confirmation_threshold_defaults_to_a_quarter_of_the_daily_budget(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    page = signed_in.get("/settings").text

    assert 'name="confirm_threshold"' in page
    assert 'value="0.5"' in page
    assert "0 = always ask" in page

    response = signed_in.post("/settings", data=_form(signed_in, confirm_threshold=""))

    assert response.status_code == 200
    assert _settings(sessions).confirm_threshold_micros is None


@pytest.mark.parametrize(
    ("value", "stored"),
    [("0", 0), ("1.234567", 1_234_567)],
)
def test_confirmation_threshold_saves_zero_and_positive_amounts(
    signed_in: TestClient, sessions: sessionmaker[Session], value: str, stored: int
) -> None:
    response = signed_in.post("/settings", data=_form(signed_in, confirm_threshold=value))

    assert response.status_code == 200
    assert _settings(sessions).confirm_threshold_micros == stored


@pytest.mark.parametrize("value", ["-0.01", "not an amount"])
def test_invalid_confirmation_threshold_keeps_the_previous_value(
    signed_in: TestClient, sessions: sessionmaker[Session], value: str
) -> None:
    assert signed_in.post("/settings", data=_form(signed_in, confirm_threshold="0.75")).status_code == 200
    before = _settings(sessions)

    response = signed_in.post("/settings", data=_form(signed_in, confirm_threshold=value))

    assert response.status_code == 422
    assert 'id="confirm_threshold-error"' in response.text
    assert "zero or a positive amount" in response.text
    assert 'name="confirm_threshold" type="text" value="0.75"' in response.text
    after = _settings(sessions)
    assert after.confirm_threshold_micros == before.confirm_threshold_micros == 750_000
    assert after.updated_at == before.updated_at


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
