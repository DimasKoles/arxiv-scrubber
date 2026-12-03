"""Per-session CSRF token helpers."""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Request

from arxiv_scrubber.adapters.store.models import Researcher

SESSION_KEY = "csrf"
FORM_FIELD = "csrf_token"
HEADER = "X-CSRF-Token"
_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def csrf_token_for(request: Request) -> str:
    """Return the session's CSRF token, creating it on first use."""
    token = request.session.get(SESSION_KEY)
    if not isinstance(token, str) or not token:
        token = secrets.token_urlsafe(32)
        request.session[SESSION_KEY] = token
    return token


async def csrf_protect(request: Request) -> None:
    """Reject state-changing requests whose token does not match the session's token."""
    if request.url.path == "/setup":
        with request.app.state.session_factory() as session:
            if session.get(Researcher, 1) is not None:
                raise HTTPException(status_code=404)
    if request.method not in _UNSAFE_METHODS:
        return
    expected = request.session.get(SESSION_KEY)
    supplied = request.headers.get(HEADER)
    if supplied is None and request.headers.get("content-type", "").startswith(
        ("application/x-www-form-urlencoded", "multipart/form-data")
    ):
        value = (await request.form()).get(FORM_FIELD)
        supplied = value if isinstance(value, str) else None
    if not expected or not supplied or not secrets.compare_digest(str(expected), supplied):
        raise HTTPException(status_code=403, detail="CSRF token missing or invalid.")
