"""Helpers shared by the web tests."""

from __future__ import annotations

from re import DOTALL, findall, search

from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import AIConnection, RoleBinding, Setting
from arxiv_scrubber.services.estimates import Estimate

PASSWORD = "correct horse battery"  # noqa: S105


def csrf_from(client: TestClient, path: str) -> str:
    """Fetch a page and read the CSRF token from its hidden field."""
    match = search(r'name="csrf_token" value="([^"]+)"', client.get(path).text)
    assert match is not None
    return match.group(1)


def complete_setup(client: TestClient) -> None:
    token = csrf_from(client, "/setup")
    response = client.post(
        "/setup",
        data={
            "csrf_token": token,
            "username": "researcher",
            "password": PASSWORD,
            "password_confirm": PASSWORD,
            "categories[]": "astro-ph.CO",
        },
    )
    assert response.status_code == 303


def add_working_connection(sessions: sessionmaker[Session]) -> None:
    """Add the roles that setup previously initialized through legacy settings."""
    with sessions.begin() as session:
        connection = AIConnection(
            kind="api",
            preset="openai",
            label="api.example.test",
            base_url="https://api.example.test/v1",
            api_key="key",
            cost_class="priced",
            status="working",
            last_error=None,
            tested_at=None,
            created_at="2026-01-01T00:00:00Z",
        )
        session.add(connection)
        session.flush()
        session.add_all(
            [
                RoleBinding(role="reading", connection_id=connection.id, model="reader", evaluated=1),
                RoleBinding(role="judging", connection_id=connection.id, model="judge", evaluated=1),
            ]
        )


def confirm_dialog(client: TestClient, dialog: str, *, htmx: bool) -> Response:
    """Submit the spend-confirmation dialog the way the browser would: its action and hidden fields."""
    form = search(r'<form method="post" action="([^"]+)"([^>]*)>(.*?)</form>', dialog, DOTALL)
    assert form is not None
    action, attrs, body = form.groups()
    if htmx:
        assert f'hx-post="{action}"' in attrs
        assert 'hx-target="#spend-confirmation"' in attrs and 'hx-swap="outerHTML"' in attrs
    else:
        assert "hx-" not in attrs
    data = dict(findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)">', body))
    return client.post(action, data=data, headers={"HX-Request": "true"} if htmx else {})


def require_confirmation(sessions: sessionmaker[Session]) -> None:
    """Make every paid start ask for confirmation first."""
    add_working_connection(sessions)
    with sessions.begin() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        settings.confirm_threshold_micros = 0


def fixed_estimate(*, high: int | None, always: bool = False, left: int | None = None) -> Estimate:
    return Estimate(
        "import",
        1,
        "identifiers",
        (),
        0 if high is not None else None,
        high,
        "price_list",
        "daily",
        left,
        False,
        None,
        always,
    )
