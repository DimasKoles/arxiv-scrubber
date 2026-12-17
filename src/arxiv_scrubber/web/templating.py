"""Jinja2 environment with autoescape on and the shared component macros."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

from babel.support import Translations
from fastapi import Request, Response
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from starlette.templating import Jinja2Templates

from arxiv_scrubber.domain.budget import micros_to_usd
from arxiv_scrubber.i18n import (
    format_date,
    format_date_range,
    format_datetime,
    format_duration,
    format_money,
    format_month,
    format_next_run,
    format_number,
    format_relative,
    format_usd_number,
    get_translations,
)
from arxiv_scrubber.web.csrf import csrf_token_for
from arxiv_scrubber.web.deps import AUTH_NO_PASSWORD, SESSION_AUTH_KEY, is_local_development_request
from arxiv_scrubber.web.i18n_routes import languages
from arxiv_scrubber.web.math_text import format_math_text, format_quote_text

WEB_DIR = Path(__file__).parent
STATIC_DIR = WEB_DIR / "static"


def static_asset_url(asset: str, *, static_dir: Path = STATIC_DIR) -> str:
    """Return a static URL whose query value identifies the file contents."""
    digest = hashlib.sha256((static_dir / asset).read_bytes()).hexdigest()
    return f"/static/{asset}?v={digest}"


def _static_asset_urls() -> dict[str, str]:
    """Build cache-busted URLs once while the application starts."""
    return {
        asset.relative_to(STATIC_DIR).as_posix(): static_asset_url(asset.relative_to(STATIC_DIR).as_posix())
        for pattern in ("*.css", "*.js")
        for asset in STATIC_DIR.rglob(pattern)
    }


STATIC_ASSET_URLS = _static_asset_urls()


def build_environment() -> Environment:
    """Create the template environment; every template renders untrusted text escaped."""
    environment = Environment(
        loader=FileSystemLoader(WEB_DIR / "templates"),
        autoescape=True,
        undefined=StrictUndefined,
        extensions=["jinja2.ext.i18n"],
    )
    environment.filters.update(
        format_datetime=format_datetime,
        format_next_run=format_next_run,
        format_date=format_date,
        format_date_range=format_date_range,
        format_duration=format_duration,
        format_month=format_month,
        format_number=format_number,
        format_usd_number=format_usd_number,
        format_money=format_money,
        format_relative=format_relative,
        math_text=format_math_text,
        quote_text=format_quote_text,
    )
    environment.globals["asset_url"] = STATIC_ASSET_URLS.__getitem__
    environment.globals.setdefault("micros_to_usd", micros_to_usd)
    cast(Any, environment).install_null_translations(newstyle=True)
    return environment


templates = Jinja2Templates(env=build_environment())


def translator(request: Request) -> Translations:
    """Catalog for the request's interface language, for texts produced in handlers."""
    return get_translations(getattr(request.state, "lang", "en"))


def render(request: Request, name: str, status_code: int = 200, **context: Any) -> Response:
    """Render a full page or fragment with the request's CSRF token available to templates."""
    language = getattr(request.state, "lang", "en")
    environment = build_environment()
    translations = translator(request)
    cast(Any, environment).install_gettext_callables(
        translations.gettext,
        translations.ngettext,
        newstyle=True,
        pgettext=translations.pgettext,
        npgettext=translations.npgettext,
    )
    context.setdefault("show_nav", False)
    context.setdefault("flash", [])
    return Jinja2Templates(env=environment).TemplateResponse(
        request,
        name,
        {
            "csrf_token": csrf_token_for(request),
            "lang": language,
            "time_zone": getattr(request.state, "time_zone", "UTC"),
            "languages": languages(),
            "local_development": is_local_development_request(request),
            "no_password_session": request.session.get(SESSION_AUTH_KEY) == AUTH_NO_PASSWORD,
            **context,
        },
        status_code=status_code,
    )
