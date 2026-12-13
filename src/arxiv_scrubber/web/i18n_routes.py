"""Language preference form action."""

from __future__ import annotations

from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, Form, HTTPException, Request, Response
from fastapi.responses import RedirectResponse

from arxiv_scrubber.adapters.store.models import Researcher, Setting
from arxiv_scrubber.i18n import SUPPORTED, is_supported
from arxiv_scrubber.web.deps import is_signed_in

router = APIRouter()
COOKIE_MAX_AGE = 365 * 24 * 60 * 60


def _safe_next(target: str) -> str:
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return "/"
    return target


@router.post("/language")
def switch_language(
    request: Request,
    lang: Annotated[str, Form()] = "",
    next: Annotated[str, Form()] = "/",  # noqa: A002
) -> Response:
    """Remember the selected language, and persist it only for a signed-in researcher."""
    if not is_supported(lang):
        raise HTTPException(status_code=422, detail="Unsupported language.")
    if is_signed_in(request):
        with request.app.state.session_factory.begin() as session:
            researcher = session.get(Researcher, 1)
            if researcher is not None:
                previous_language = researcher.ui_language
                researcher.ui_language = lang
                if lang != "en" and previous_language in {None, "en"}:
                    settings = session.get(Setting, 1)
                    if settings is not None:
                        settings.explanations_follow_ui = 1
    response = RedirectResponse(_safe_next(next), status_code=303)
    response.set_cookie("lang", lang, max_age=COOKIE_MAX_AGE, samesite="lax")
    return response


def languages() -> tuple[str, ...]:
    """Expose the supported values to templates without duplicating the policy."""
    return SUPPORTED
