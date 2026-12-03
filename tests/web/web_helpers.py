"""Helpers shared by the web tests."""

from __future__ import annotations

from re import search

from fastapi.testclient import TestClient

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
            "provider_base_url": "https://api.example.test/v1",
            "provider_api_key": "sk-secret-key",
            "categories[]": "astro-ph.CO",
        },
    )
    assert response.status_code == 303
