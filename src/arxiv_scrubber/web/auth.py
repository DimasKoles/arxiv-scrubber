"""Sign-in, sign-out, and the failed-attempt throttle."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Annotated
from urllib.parse import urlsplit

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import APIRouter, Depends, Form, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Researcher, Setting, SigninAttempt
from arxiv_scrubber.web.deps import (
    AUTH_LOCAL_DEVELOPMENT,
    AUTH_NO_PASSWORD,
    AUTH_PASSWORD,
    SESSION_AUTH_KEY,
    SESSION_USER_KEY,
    get_session,
    is_local_development_request,
    sign_in_without_password,
)
from arxiv_scrubber.web.templating import render, translator

router = APIRouter()

password_hasher = PasswordHasher()
_DUMMY_HASH = password_hasher.hash("not-a-real-password")
_WINDOW = timedelta(minutes=15)
_FREE_FAILURES = 5
_MAX_WAIT_SECONDS = 300
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def start_session(
    request: Request,
    researcher: Researcher,
    time_zone: str = "UTC",
    *,
    local_development: bool = False,
    no_password: bool = False,
) -> None:
    """Mark the session as signed in, dropping earlier session data (including its CSRF token)."""
    request.session.clear()
    request.session[SESSION_USER_KEY] = 1
    if local_development:
        request.session[SESSION_AUTH_KEY] = AUTH_LOCAL_DEVELOPMENT
    elif no_password:
        request.session[SESSION_AUTH_KEY] = AUTH_NO_PASSWORD
    else:
        request.session[SESSION_AUTH_KEY] = AUTH_PASSWORD
    request.session["time_zone"] = time_zone


def throttle_wait(session: Session, now: datetime) -> int:
    """Seconds the visitor must still wait before a sign-in attempt is evaluated (0 = none)."""
    cutoff = (now - _WINDOW).strftime(_TIME_FORMAT)
    failures = session.scalar(
        select(func.count())
        .select_from(SigninAttempt)
        .where(SigninAttempt.success == 0, SigninAttempt.attempted_at > cutoff)
    )
    if not failures or failures < _FREE_FAILURES:
        return 0
    last_failure = session.scalar(
        select(func.max(SigninAttempt.attempted_at)).where(
            SigninAttempt.success == 0, SigninAttempt.attempted_at > cutoff
        )
    )
    assert last_failure is not None  # noqa: S101 - failures > 0 implies a latest row
    delay = min(2 ** min(failures - _FREE_FAILURES, 10) * 5, _MAX_WAIT_SECONDS)
    ready_at = datetime.strptime(last_failure, _TIME_FORMAT).replace(tzinfo=UTC) + timedelta(seconds=delay)
    return max(0, math.ceil((ready_at - now).total_seconds()))


def _record_attempt(session: Session, now: datetime, *, success: bool) -> None:
    session.add(SigninAttempt(attempted_at=now.strftime(_TIME_FORMAT), success=int(success)))
    session.commit()


def _safe_next(target: str | None) -> str:
    """Accept only a local absolute path as the post-sign-in destination."""
    if not target:
        return "/"
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return "/"
    return target


def _signin_page(request: Request, status_code: int, next_target: str, banner: tuple[str, str] | None) -> Response:
    return render(request, "signin.html", status_code=status_code, next_target=next_target, notice=banner)


@router.get("/signin")
def signin_page(request: Request, session: Annotated[Session, Depends(get_session)], next: str = "/") -> Response:  # noqa: A002
    """Show the sign-in form, or send the visitor to the setup wizard while no account exists."""
    researcher = session.get(Researcher, 1)
    if researcher is None:
        return RedirectResponse("/setup", status_code=303)
    next_target = _safe_next(next)
    if is_local_development_request(request):
        settings = session.get(Setting, 1)
        start_session(
            request, researcher, settings.time_zone if settings is not None else "UTC", local_development=True
        )
        return RedirectResponse(next_target, status_code=303)
    if sign_in_without_password(request):
        return RedirectResponse(next_target, status_code=303)
    if not researcher.password_hash:
        _ = translator(request).gettext
        notice = _("This account has no password: open the app at http://127.0.0.1 or http://localhost.")
        return _signin_page(request, 200, next_target, ("info", notice))
    return _signin_page(request, 200, next_target, None)


@router.post("/signin")
def signin(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    username: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
    next: Annotated[str, Form()] = "/",  # noqa: A002
) -> Response:
    """Check credentials, throttling repeated failures."""
    _ = translator(request).gettext
    researcher = session.get(Researcher, 1)
    if researcher is None:
        return RedirectResponse("/setup", status_code=303)
    now = datetime.now(UTC)
    next_target = _safe_next(next)
    wait = throttle_wait(session, now)
    if wait > 0:
        notice = _("Too many attempts, try again in %(seconds)s s.") % {"seconds": wait}
        return _signin_page(request, 429, next_target, ("warning", notice))
    if _credentials_match(researcher, username, password):
        _record_attempt(session, now, success=True)
        settings = session.get(Setting, 1)
        start_session(request, researcher, settings.time_zone if settings is not None else "UTC")
        return RedirectResponse(next_target, status_code=303)
    _record_attempt(session, now, success=False)
    return _signin_page(request, 401, next_target, ("error", _("Sign-in failed.")))


def _credentials_match(researcher: Researcher, username: str, password: str) -> bool:
    """Verify the password even for a wrong username so both failures cost the same."""
    try:
        password_hasher.verify(researcher.password_hash, password)
        password_ok = True
    except (VerificationError, InvalidHashError):
        password_ok = False
    return password_ok and username == researcher.username


@router.post("/signout")
def signout(request: Request) -> Response:
    """Clear the session cookie."""
    request.session.clear()
    return RedirectResponse("/signin", status_code=303)
