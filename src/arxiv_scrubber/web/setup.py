"""First-run setup wizard: creates the single researcher account and initial settings."""

from __future__ import annotations

import re
import secrets
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import ProfileCategory, Researcher, Setting
from arxiv_scrubber.config import DEFAULT_MODEL_ANALYSE, DEFAULT_MODEL_EXTRACT, DEFAULT_MODEL_SCREEN
from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.domain.profile import validate_profile
from arxiv_scrubber.i18n import is_supported
from arxiv_scrubber.web.auth import password_hasher, start_session
from arxiv_scrubber.web.deps import get_session, is_local_development_request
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
    provider_base_url: str,
    categories: list[str],
    *,
    require_password: bool,
) -> dict[str, str]:
    translations = translator(request)
    _ = translations.gettext
    errors: dict[str, str] = {}
    if not username.strip():
        errors["username"] = _("Enter a username.")
    if require_password and len(password) < MIN_PASSWORD_LENGTH:
        errors["password"] = translations.ngettext(
            "Use at least %(count)s character.", "Use at least %(count)s characters.", MIN_PASSWORD_LENGTH
        ) % {"count": MIN_PASSWORD_LENGTH}
    elif require_password and password != password_confirm:
        errors["password_confirm"] = _("The passwords do not match.")  # noqa: S105
    url = urlsplit(provider_base_url.strip())
    if url.scheme not in ("http", "https") or not url.netloc:
        errors["provider_base_url"] = _("Enter an http:// or https:// address.")
    try:
        validate_profile(categories, [], [])
    except ProfileInvalid as error:
        errors["categories"] = render_message(error.message, translations)
    return errors


def _no_researcher(session: Session) -> None:
    if session.get(Researcher, 1) is not None:
        raise HTTPException(status_code=404)


@router.get("/setup")
def setup_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show the wizard while no account exists."""
    _no_researcher(session)
    return render(request, "setup.html", values={}, errors={})


@router.post("/setup")
def setup(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    username: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
    password_confirm: Annotated[str, Form()] = "",
    provider_base_url: Annotated[str, Form()] = "",
    provider_api_key: Annotated[str, Form()] = "",
    categories: Annotated[list[str] | None, Form(alias="categories[]")] = None,
) -> Response:
    """Create the account, the settings row and the subscribed categories, then sign in."""
    _no_researcher(session)
    codes = _parse_categories(categories or [])
    local_development = is_local_development_request(request)
    errors = _validate(
        request,
        username,
        password,
        password_confirm,
        provider_base_url,
        codes,
        require_password=not local_development,
    )
    if errors:
        values = {"username": username, "provider_base_url": provider_base_url, "categories": " ".join(codes)}
        return render(request, "setup.html", status_code=422, values=values, errors=errors)
    now = utcnow_iso()
    cookie_language = request.cookies.get("lang")
    researcher = Researcher(
        id=1,
        username=username.strip(),
        password_hash=password_hasher.hash(password if not local_development else secrets.token_urlsafe(32)),
        ui_language=cookie_language if is_supported(cookie_language) else None,
        created_at=now,
    )
    session.add(researcher)
    # Core insert: columns left out take the table's defaults (budget, top_n, threshold, embedding model).
    session.execute(
        insert(Setting).values(
            id=1,
            provider_base_url=provider_base_url.strip(),
            provider_api_key=provider_api_key or None,
            model_screen=DEFAULT_MODEL_SCREEN,
            model_analyse=DEFAULT_MODEL_ANALYSE,
            model_extract=DEFAULT_MODEL_EXTRACT,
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
    start_session(request, researcher, "UTC", local_development=local_development)
    return RedirectResponse("/", status_code=303)
