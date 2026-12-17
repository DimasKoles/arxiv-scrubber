"""Locale negotiation, switching, and localized rendering."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Researcher, Setting
from arxiv_scrubber.i18n import negotiate

from .web_helpers import complete_setup, csrf_from


@pytest.mark.parametrize(
    ("researcher_lang", "cookie_lang", "accept_language", "expected"),
    [
        ("ru", "uk", "uk-UA, en;q=0.8", "ru"),
        (None, "uk", "ru, en;q=0.8", "uk"),
        (None, None, "uk-UA, ru;q=0.8", "uk"),
        (None, None, "de-DE, fr;q=0.8", "en"),
    ],
)
def test_negotiate_uses_saved_language_then_cookie_then_browser(
    researcher_lang: str | None, cookie_lang: str | None, accept_language: str, expected: str
) -> None:
    assert negotiate(researcher_lang, cookie_lang, accept_language) == expected


def test_visitor_switches_language_in_their_cookie_only(account: TestClient, sessions: sessionmaker[Session]) -> None:
    response = account.get("/signin", headers={"Accept-Language": "ru"})
    assert 'lang="ru"' in response.text
    token = csrf_from(account, "/signin")

    response = account.post("/language", data={"csrf_token": token, "lang": "uk", "next": "/signin"})

    assert response.status_code == 303
    assert response.headers["location"] == "/signin"
    assert account.cookies.get("lang") == "uk"
    with sessions() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        assert researcher.ui_language is None
    assert 'lang="uk"' in account.get("/signin").text


def test_signed_in_switcher_saves_the_researcher_language(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/")

    response = signed_in.post("/language", data={"csrf_token": token, "lang": "ru", "next": "/"})

    assert response.status_code == 303
    assert signed_in.cookies.get("lang") == "ru"
    with sessions() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        assert researcher.ui_language == "ru"


def test_switching_to_a_non_english_interface_enables_local_explanations_by_default(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    response = signed_in.post("/language", data={"csrf_token": csrf_from(signed_in, "/"), "lang": "ru", "next": "/"})

    assert response.status_code == 303
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None and settings.explanations_follow_ui == 1


def test_saved_language_overrides_an_existing_signed_in_session(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/")
    response = signed_in.post("/language", data={"csrf_token": token, "lang": "uk", "next": "/"})
    assert response.status_code == 303

    with sessions.begin() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        researcher.ui_language = "ru"

    assert 'lang="ru"' in signed_in.get("/").text


def test_setup_copies_the_visitor_language_cookie(client: TestClient, sessions: sessionmaker[Session]) -> None:
    token = csrf_from(client, "/setup")
    switch = client.post("/language", data={"csrf_token": token, "lang": "uk", "next": "/setup"})
    assert switch.status_code == 303

    complete_setup(client)

    with sessions() as session:
        researcher = session.get(Researcher, 1)
        assert researcher is not None
        assert researcher.ui_language == "uk"


def test_setup_saves_the_browser_language_for_model_explanations(
    client: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(client, "/setup")
    response = client.post(
        "/setup",
        headers={"Accept-Language": "ru-RU"},
        data={
            "csrf_token": token,
            "username": "researcher",
            "password": "correct horse battery",
            "password_confirm": "correct horse battery",
            "categories[]": "astro-ph.CO",
        },
    )

    assert response.status_code == 303
    with sessions() as session:
        researcher = session.get(Researcher, 1)
        settings = session.get(Setting, 1)
        assert researcher is not None and researcher.ui_language == "ru"
        assert settings is not None and settings.explanations_follow_ui == 1


def test_locale_filters_use_babel_conventions_and_researcher_time_zone(signed_in: TestClient) -> None:
    response = signed_in.get("/", headers={"Accept-Language": "uk"})
    assert 'lang="uk"' in response.text

    from arxiv_scrubber.web.templating import build_environment

    rendered = (
        build_environment()
        .from_string("{{ value|format_datetime }}|{{ 1234567.5|format_number }}|{{ 12.5|format_money }}")
        .render(value=datetime(2026, 5, 10, 12, 30, tzinfo=UTC), lang="ru", time_zone="Europe/Kyiv")
    )
    date, number, money = rendered.split("|")
    assert "15:30" in date
    assert "1" in number and "567" in number
    assert "12" in money and "$" in money


def test_date_range_filter_uses_a_single_locale_aware_range() -> None:
    from arxiv_scrubber.web.templating import build_environment

    rendered = (
        build_environment()
        .from_string("{{ start|format_date_range(end) }}")
        .render(start="2026-12-09", end="2026-12-10", lang="ru")
    )

    assert rendered == "9–10 декабря 2026"


def test_small_amounts_keep_four_decimals_in_every_locale() -> None:
    from arxiv_scrubber.web.templating import build_environment

    template = build_environment().from_string("{{ value|format_money }}")

    assert template.render(value="0.0021", lang="en") == "$0.0021"
    assert "0,0021" in template.render(value="0.0021", lang="ru")
    assert template.render(value="0.5", lang="en") == "$0.50"


@pytest.mark.parametrize("lang", ["uk", "ru"])
def test_babel_uses_three_plural_forms_for_supported_slavic_languages(lang: str) -> None:
    from babel import Locale

    locale = Locale.parse(lang)
    assert {str(locale.plural_form(value)) for value in (1, 2, 5)} == {"one", "few", "many"}
