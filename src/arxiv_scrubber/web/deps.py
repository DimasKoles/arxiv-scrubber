"""Shared request dependencies: database session, configuration, and authorization."""

from __future__ import annotations

from collections.abc import Iterator
from ipaddress import ip_address
from typing import Annotated, Any
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Researcher, Setting
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.i18n import negotiate
from arxiv_scrubber.web.csrf import csrf_protect

__all__ = [
    "AUTH_LOCAL_DEVELOPMENT",
    "AUTH_NO_PASSWORD",
    "AUTH_PASSWORD",
    "SESSION_AUTH_KEY",
    "SESSION_USER_KEY",
    "SigninRequired",
    "csrf_protect",
    "get_config",
    "get_session",
    "is_signed_in",
    "is_local_development_request",
    "is_local_host",
    "method_edits",
    "require_researcher",
    "sign_in_without_password",
    "signin_redirect",
]

SESSION_USER_KEY = "researcher_id"
SESSION_AUTH_KEY = "authentication"
AUTH_PASSWORD = "password"  # noqa: S105 - session authentication type, not a credential
AUTH_LOCAL_DEVELOPMENT = "local-development"
AUTH_NO_PASSWORD = "no-password"  # noqa: S105 - session authentication type, not a credential
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_METHOD_TEXT_PREFIX = "method_text_"


def method_edits(form: Any) -> dict[int, str]:
    """Read the edited texts of method proposals (``method_text_<proposal id>``) from a submitted form."""
    return {
        int(key[len(_METHOD_TEXT_PREFIX) :]): value
        for key, value in form.items()
        if key.startswith(_METHOD_TEXT_PREFIX) and key[len(_METHOD_TEXT_PREFIX) :].isdigit() and isinstance(value, str)
    }


class SigninRequired(Exception):  # noqa: N818 - control-flow signal, not an error condition
    """Raised when a route is reached without a valid session."""


def signin_redirect(request: Request) -> Response:
    """Send a visitor to sign-in, or straight to setup while no account exists.

    HX-Redirect for HTMX requests, a redirect otherwise.
    """
    with request.app.state.session_factory() as session:
        no_account = session.get(Researcher, 1) is None
    htmx = request.headers.get("HX-Request") == "true"
    if no_account:
        return Response(status_code=200, headers={"HX-Redirect": "/setup"}) if htmx else RedirectResponse("/setup", 303)
    if htmx:
        return Response(status_code=200, headers={"HX-Redirect": "/signin"})
    target = "/signin"
    if request.method == "GET":
        query = f"?{request.url.query}" if request.url.query else ""
        target += "?" + urlencode({"next": request.url.path + query})
    return RedirectResponse(target, status_code=303)


def get_config(request: Request) -> AppConfig:
    """Return the configuration the application was created with."""
    config: AppConfig = request.app.state.config
    return config


def get_session(request: Request) -> Iterator[Session]:
    """Yield a database session that is closed after the request."""
    with request.app.state.session_factory() as session:
        yield session


def is_signed_in(request: Request) -> bool:
    """Whether the request carries a session valid for this authentication boundary."""
    if request.session.get(SESSION_USER_KEY) != 1:
        return False
    authentication = request.session.get(SESSION_AUTH_KEY)
    if authentication == AUTH_PASSWORD:
        return True
    if authentication == AUTH_NO_PASSWORD:
        return is_local_host(request)
    return authentication == AUTH_LOCAL_DEVELOPMENT and is_local_development_request(request)


def is_local_host(request: Request) -> bool:
    """Accept only literal local Host names and addresses, with an optional port."""
    try:
        host = urlsplit("//" + request.headers.get("host", "")).hostname
    except ValueError:
        return False
    return host in _LOCAL_HOSTS


def is_local_development_request(request: Request) -> bool:
    """Whether an explicitly enabled local mode request arrived over a loopback connection."""
    client = request.client
    if not request.app.state.config.local_development or client is None:
        return False
    try:
        return ip_address(client.host).is_loopback
    except ValueError:
        return False


def sign_in_local_development_request(request: Request) -> bool:
    """Create a boundary-scoped session for the existing local researcher, if permitted."""
    if not is_local_development_request(request):
        return False
    with request.app.state.session_factory() as session:
        researcher = session.get(Researcher, 1)
        settings = session.get(Setting, 1)
    if researcher is None:
        return False
    request.session.clear()
    request.session[SESSION_USER_KEY] = researcher.id
    request.session[SESSION_AUTH_KEY] = AUTH_LOCAL_DEVELOPMENT
    request.session["time_zone"] = settings.time_zone if settings is not None else "UTC"
    return True


def sign_in_without_password(request: Request) -> bool:
    """Open a session for a researcher who chose no password, only when the app is addressed as localhost.

    The Host check keeps a DNS-rebinding page on another origin from getting a session.
    """
    if not is_local_host(request):
        return False
    with request.app.state.session_factory() as session:
        researcher = session.get(Researcher, 1)
        settings = session.get(Setting, 1)
    if researcher is None or researcher.password_hash:
        return False
    request.session.clear()
    request.session[SESSION_USER_KEY] = researcher.id
    request.session[SESSION_AUTH_KEY] = AUTH_NO_PASSWORD
    request.session["time_zone"] = settings.time_zone if settings is not None else "UTC"
    return True


def require_researcher(request: Request, session: Annotated[Session, Depends(get_session)]) -> Researcher:
    """Return the signed-in researcher or send the visitor to the sign-in page."""
    researcher = session.get(Researcher, 1) if is_signed_in(request) else None
    if researcher is None:
        raise SigninRequired
    request.state.lang = negotiate(
        researcher.ui_language, request.cookies.get("lang"), request.headers.get("accept-language")
    )
    return researcher
