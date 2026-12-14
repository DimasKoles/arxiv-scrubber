"""First-run setup wizard: creates the single researcher account and initial settings."""

from __future__ import annotations

import re
import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import ProfileCategory, Researcher, Setting
from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.domain.profile import validate_profile
from arxiv_scrubber.i18n import is_supported, negotiate
from arxiv_scrubber.web.auth import password_hasher, start_session
from arxiv_scrubber.web.deps import get_session, is_local_development_request, is_local_host
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.templating import render, translator

router = APIRouter()

MIN_PASSWORD_LENGTH = 12


def _parse_categories(values: list[str]) -> list[str]:
    """Split comma- or whitespace-separated category codes, dropping duplicates in order."""
    codes = [code for value in values for code in re.split(r"[,\s]+", value) if code]
    return list(dict.fromkeys(codes))


def _validate(
    request: Request,
    username: str,
    password: str,
    password_confirm: str,
    categories: list[str],
    *,
    password_optional: bool,
) -> dict[str, str]:
    translations = translator(request)
    _ = translations.gettext
    errors: dict[str, str] = {}
    if not username.strip():
        errors["username"] = _("Enter a username.")
    skip_password = password_optional and not password and not password_confirm
    if not skip_password and len(password) < MIN_PASSWORD_LENGTH:
        errors["password"] = translations.ngettext(
            "Use at least %(count)s character.", "Use at least %(count)s characters.", MIN_PASSWORD_LENGTH
        ) % {"count": MIN_PASSWORD_LENGTH}
    elif not skip_password and password != password_confirm:
        errors["password_confirm"] = _("The passwords do not match.")  # noqa: S105
    try:
        validate_profile(categories, [], [])
    except ProfileInvalid as error:
        errors["categories"] = render_message(error.message, translations)
    return errors


def _password_hash(password: str, *, local_development: bool) -> str:
    """Hash the chosen password; an empty one is stored as "" (no password, localhost-only sign-in)."""
    if local_development:
        return password_hasher.hash(secrets.token_urlsafe(32))
    return password_hasher.hash(password) if password else ""


def _no_researcher(session: Session) -> None:
    if session.get(Researcher, 1) is not None:
        raise HTTPException(status_code=404)


@router.get("/setup")
def setup_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show the wizard while no account exists."""
    _no_researcher(session)
    return render(request, "setup.html", values={}, errors={}, password_optional=is_local_host(request))


@router.post("/setup")
def setup(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    username: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
    password_confirm: Annotated[str, Form()] = "",
    categories: Annotated[list[str] | None, Form(alias="categories[]")] = None,
) -> Response:
    """Create the account, the settings row and the subscribed categories, then sign in."""
    _no_researcher(session)
    codes = _parse_categories(categories or [])
    local_development = is_local_development_request(request)
    # Without a password the app opens only when addressed as localhost, so the field is optional only there.
    password_optional = local_development or is_local_host(request)
    errors = _validate(
        request,
        username,
        password,
        password_confirm,
        codes,
        password_optional=password_optional,
    )
    if errors:
        values = {"username": username, "categories": " ".join(codes)}
        return render(
            request,
            "setup.html",
            status_code=422,
            values=values,
            errors=errors,
            password_optional=is_local_host(request),
        )
    now = utcnow_iso()
    cookie_language = request.cookies.get("lang")
    interface_language = negotiate(None, cookie_language, request.headers.get("accept-language"))
    # A non-English browser locale is already the visible interface during setup.
    # Save it so the worker, which has no request headers, asks the model for the
    # same language. Keep an English browser fallback unset so later browser
    # locale negotiation can still choose a visitor's preferred non-English UI.
    saved_language = (
        cookie_language
        if is_supported(cookie_language)
        else interface_language
        if interface_language in {"ru", "uk"}
        else None
    )
    researcher = Researcher(
        id=1,
        username=username.strip(),
        password_hash=_password_hash(password, local_development=local_development),
        ui_language=saved_language,
        created_at=now,
    )
    session.add(researcher)
    # Core insert: columns left out take the table's defaults (budget, top_n, threshold, embedding model).
    session.execute(
        insert(Setting).values(
            id=1,
            explanations_follow_ui=int(saved_language in {"ru", "uk"}),
            updated_at=now,
        )
    )
    session.add_all(ProfileCategory(category=code, created_at=now) for code in codes)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        _no_researcher(session)  # a concurrent setup won the race: 404; any other violation is a bug
        raise
    start_session(
        request, researcher, "UTC", local_development=local_development, no_password=not researcher.password_hash
    )
    return RedirectResponse("/connections", status_code=303)
