"""Locale negotiation, gettext catalogs, and Babel formatting helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from babel import Locale
from babel.dates import format_datetime as babel_format_datetime
from babel.dates import format_timedelta
from babel.numbers import format_currency, format_decimal
from babel.support import Translations
from jinja2 import pass_context

SUPPORTED = ("en", "uk", "ru")
_LOCALES_DIR = Path(__file__).parent / "locales"


def is_supported(language: str | None) -> bool:
    """Whether a value is one of the interface languages exactly."""
    return language in SUPPORTED


def negotiate(researcher_lang: str | None, cookie_lang: str | None, accept_language: str | None) -> str:
    """Pick a locale in the documented saved-choice, cookie, browser order."""
    for language in (researcher_lang, cookie_lang):
        if isinstance(language, str) and is_supported(language):
            return language
    preferred = [part.split(";", 1)[0].strip() for part in (accept_language or "").split(",")]
    matched = Locale.negotiate((value for value in preferred if value), SUPPORTED, sep="-")
    language = matched.language if matched is not None else None
    return language or "en"


@lru_cache(maxsize=len(SUPPORTED))
def get_translations(language: str) -> Translations:
    """Load a compiled gettext catalog, falling back to English message ids."""
    if not is_supported(language):
        language = "en"
    translations = Translations.load(_LOCALES_DIR, locales=[language], domain="messages")
    return translations if isinstance(translations, Translations) else Translations()


def _locale(context: Any) -> str:
    language = context.get("lang", "en")
    return language if is_supported(language) else "en"


@pass_context
def format_datetime(context: Any, value: Any, format: str = "medium") -> str:  # noqa: A002
    """Format a datetime in the researcher's selected time zone and interface locale."""
    time_zone = context.get("time_zone", "UTC")
    try:
        zone = ZoneInfo(time_zone)
    except ZoneInfoNotFoundError:
        zone = ZoneInfo("UTC")
    return babel_format_datetime(value, format=format, tzinfo=zone, locale=_locale(context))


@pass_context
def format_number(context: Any, value: Any) -> str:
    """Format a decimal value using the interface locale."""
    return format_decimal(value, locale=_locale(context))


@pass_context
def format_money(context: Any, value: Any) -> str:
    """Format a USD amount using the interface locale."""
    return format_currency(value, "USD", locale=_locale(context))


@pass_context
def format_relative(
    context: Any,
    value: Any,
    granularity: Literal["year", "month", "week", "day", "hour", "minute", "second"] = "second",
) -> str:
    """Format a timedelta relative to now using the interface locale."""
    return format_timedelta(value, granularity=granularity, add_direction=True, locale=_locale(context))
