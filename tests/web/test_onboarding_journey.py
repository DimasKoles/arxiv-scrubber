"""First-install guidance keeps the paid review behind explicit confirmation."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Job, Setting

from .web_helpers import csrf_from


def test_setup_redirects_to_connections_without_saving_legacy_provider_settings(
    client, sessions: sessionmaker[Session]
) -> None:
    page = client.get("/setup")

    assert "Base URL" not in page.text
    assert "API key" not in page.text
    assert "does not start a paid review" in page.text

    response = client.post(
        "/setup",
        data={
            "csrf_token": csrf_from(client, "/setup"),
            "username": "researcher",
            "password": "correct horse battery",
            "password_confirm": "correct horse battery",
            "categories[]": "astro-ph.CO",
        },
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/connections"
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        assert settings.provider_base_url is None and settings.provider_api_key is None
        assert session.scalars(select(Job)).all() == []


def test_empty_home_has_one_first_step_and_profile_explains_the_path(signed_in) -> None:
    home = signed_in.get("/")
    profile = signed_in.get("/profile")

    assert "Build your research profile" in home.text
    assert 'href="/profile"' in home.text
    assert "Then estimate your initial review" in profile.text
    assert "only after you confirm the estimate and set a one-off limit" in profile.text


def test_review_start_explains_when_results_and_daily_digest_arrive(signed_in) -> None:
    page = signed_in.get("/review/start")

    assert "No model call is made on this page." in page.text
    assert "After confirmation, the review appears here as papers are processed." in page.text
    assert "Your first daily digest appears after the next arXiv announcement" in page.text
