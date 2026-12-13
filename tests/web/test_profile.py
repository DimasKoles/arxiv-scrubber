"""Interest-profile page behaviour (AC-01 and AC-02)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    Job,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Researcher,
    Setting,
)

from .web_helpers import add_working_connection, csrf_from


def test_profile_save_replaces_profile_and_enqueues_embedding(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post(
        "/profile",
        data={
            "csrf_token": token,
            "categories[]": ["astro-ph.CO", "gr-qc"],
            "topics": "CMB lensing\nprimordial gravitational waves\nlate-time cosmology",
            "keywords": "B-modes\ntensor-to-scalar",
        },
    )

    assert response.status_code == 200
    assert "Profile saved" in response.text
    assert response.text.index("Profile saved") < response.text.index('<section class="page page-profile">')
    with sessions() as session:
        assert session.scalars(select(ProfileCategory.category).order_by(ProfileCategory.category)).all() == [
            "astro-ph.CO",
            "gr-qc",
        ]
        assert [
            (topic.kind, topic.text) for topic in session.scalars(select(ProfileTopic).order_by(ProfileTopic.id))
        ] == [
            ("topic", "CMB lensing"),
            ("topic", "primordial gravitational waves"),
            ("topic", "late-time cosmology"),
            ("keyword", "B-modes"),
            ("keyword", "tensor-to-scalar"),
        ]
        assert session.get(Setting, 1).profile_revision == 1  # type: ignore[union-attr]
        job = session.scalar(select(Job))
        assert job is not None
        assert (job.type, job.idempotency_key) == ("embed_profile", "embed_profile:1")


def test_profile_requires_a_category_without_changing_the_saved_profile(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post(
        "/profile",
        data={"csrf_token": token, "topics": "new topic", "keywords": "new keyword"},
    )

    assert response.status_code == 422
    assert "At least one arXiv category is needed" in response.text
    with sessions() as session:
        assert session.scalars(select(ProfileCategory.category)).all() == ["astro-ph.CO"]
        assert session.scalars(select(ProfileTopic)).all() == []
        assert session.get(Setting, 1).profile_revision == 0  # type: ignore[union-attr]
        assert session.scalars(select(Job)).all() == []


def test_profile_saves_methods_and_method_categories_after_the_one_time_notice(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/profile")
    data = {
        "csrf_token": token,
        "categories[]": "astro-ph.CO",
        "topics": "CMB lensing",
        "keywords": "B-modes",
        "methods": "Bayesian inference",
        "method_categories": "stat.ML",
    }

    notice = signed_in.post("/profile", data=data)

    assert notice.status_code == 422
    assert "Methods are sent to the language-model provider whenever papers are judged." in notice.text
    saved = signed_in.post("/profile", data=data | {"methods_disclosure_ack": "yes"})
    assert saved.status_code == 200
    with sessions() as session:
        assert [(item.kind, item.text) for item in session.scalars(select(ProfileTopic).order_by(ProfileTopic.id))] == [
            ("topic", "CMB lensing"),
            ("keyword", "B-modes"),
            ("method", "Bayesian inference"),
        ]
        assert session.scalars(select(ProfileMethodCategory.category)).all() == ["stat.ML"]
        researcher = session.get(Researcher, 1)
        assert researcher is not None and researcher.methods_disclosure_ack_at is not None


def test_profile_shows_method_consent_before_the_first_save(signed_in: TestClient) -> None:
    page = signed_in.get("/profile")

    assert "I understand that methods are sent to the language-model provider whenever papers are judged." in page.text
    assert 'id="methods_disclosure_ack" name="methods_disclosure_ack"' in page.text
    assert 'for="methods_disclosure_ack">I understand that methods are sent to the language-model provider' in page.text


def test_profile_invalid_method_keeps_the_saved_profile(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    token = csrf_from(signed_in, "/profile")
    response = signed_in.post(
        "/profile",
        data={
            "csrf_token": token,
            "categories[]": "astro-ph.CO",
            "methods": "x" * 201,
        },
    )

    assert response.status_code == 422
    assert "must be between 1 and 200 characters" in response.text
    with sessions() as session:
        assert session.scalars(select(ProfileCategory.category)).all() == ["astro-ph.CO"]
        assert session.scalars(select(ProfileTopic)).all() == []


def test_profile_reports_an_empty_method_and_keeps_the_saved_profile(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/profile")
    response = signed_in.post(
        "/profile",
        data={
            "csrf_token": token,
            "categories[]": "astro-ph.CO",
            "methods": "Bayesian inference\n\nMarkov chain Monte Carlo",
        },
    )

    assert response.status_code == 422
    assert "must be between 1 and 200 characters" in response.text
    assert 'id="methods-error"' in response.text
    with sessions() as session:
        assert session.scalars(select(ProfileTopic)).all() == []


def test_profile_rejects_duplicate_method_categories_without_a_server_error(signed_in: TestClient) -> None:
    token = csrf_from(signed_in, "/profile")
    response = signed_in.post(
        "/profile",
        data={
            "csrf_token": token,
            "categories[]": "astro-ph.CO",
            "method_categories": "stat.ML\nstat.ML",
        },
    )

    assert response.status_code == 422
    assert "Method category" in response.text
    assert "is duplicated." in response.text
    assert 'id="method_categories-error"' in response.text


def test_profile_validation_error_has_a_banner_focuses_the_invalid_field_and_keeps_values(
    signed_in: TestClient,
) -> None:
    token = csrf_from(signed_in, "/profile")
    response = signed_in.post(
        "/profile",
        data={
            "csrf_token": token,
            "categories[]": "astro-ph.CO",
            "topics": "CMB lensing",
            "methods": "Bayesian inference",
            "method_categories": "статистический вывод",
        },
    )

    assert response.status_code == 422
    assert "Profile not saved: fix the highlighted field" in response.text
    assert 'id="method_categories-error"' in response.text
    assert 'id="method_categories"' in response.text
    assert 'document.getElementById("method_categories").focus()' in response.text
    assert "CMB lensing" in response.text
    assert "Bayesian inference" in response.text
    assert "статистический" in response.text
    assert "вывод" in response.text


def test_profile_shows_method_errors_in_the_methods_field(signed_in: TestClient) -> None:
    token = csrf_from(signed_in, "/profile")
    response = signed_in.post(
        "/profile",
        data={
            "csrf_token": token,
            "categories[]": "astro-ph.CO",
            "methods": "topic models\ntopic models",
        },
    )

    assert response.status_code == 422
    assert 'id="methods-error"' in response.text
    assert 'id="topics-error"' not in response.text


def test_profile_explains_that_method_categories_need_methods(signed_in: TestClient) -> None:
    token = csrf_from(signed_in, "/profile")
    response = signed_in.post(
        "/profile",
        data={
            "csrf_token": token,
            "categories[]": "astro-ph.CO",
            "method_categories": "stat.ML",
        },
    )

    assert response.status_code == 200
    assert "Method categories contribute papers only once at least one method is listed." in response.text
    assert (
        "Method categories contribute papers only once at least one method is listed." in signed_in.get("/profile").text
    )


def test_profile_places_the_consent_checkbox_right_after_the_methods_field(signed_in: TestClient) -> None:
    html = signed_in.get("/profile").text

    methods_end = html.index("</textarea>", html.index('id="methods"'))
    consent = html.index('id="methods_disclosure_ack"')
    assert methods_end < consent < html.index('id="method_categories"')


def test_profile_missing_consent_error_sits_next_to_the_checkbox(signed_in: TestClient) -> None:
    token = csrf_from(signed_in, "/profile")
    response = signed_in.post(
        "/profile", data={"csrf_token": token, "categories[]": "astro-ph.CO", "methods": "Bayesian inference"}
    )

    assert response.status_code == 422
    html = response.text
    assert html.index('id="methods_disclosure_ack"') < html.index('id="methods_disclosure_ack-error"')
    assert 'document.getElementById("methods_disclosure_ack").focus()' in html


def test_profile_has_one_save_action_and_a_closed_custom_category_section(signed_in: TestClient) -> None:
    html = signed_in.get("/profile").text

    assert html.count(">Save</button>") == 1
    assert '<details class="custom-category">' in html
    assert 'href="/claims"' in html


def test_profile_shows_selected_categories_as_chips_above_the_collapsed_list(signed_in: TestClient) -> None:
    html = signed_in.get("/profile").text

    chips = html.index("data-picker-chips")
    assert chips < html.index("data-picker-list")
    assert 'data-chip="astro-ph.CO"' in html[chips:]


def test_saved_profile_offers_the_next_onboarding_step_as_a_button(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    data = {"categories[]": "astro-ph.CO", "topics": "CMB lensing"}

    first = signed_in.post("/profile", data=data | {"csrf_token": csrf_from(signed_in, "/profile")})
    assert 'class="button" href="/connections">Next: connect a model</a>' in first.text

    add_working_connection(sessions)
    second = signed_in.post("/profile", data=data | {"csrf_token": csrf_from(signed_in, "/profile")})
    assert 'class="button" href="/review/start">Next: start the initial review</a>' in second.text
    assert "Next: connect a model" not in second.text

    assert "Next: " not in signed_in.get("/profile").text
