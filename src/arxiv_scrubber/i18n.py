"""Locale negotiation, gettext catalogs, and Babel formatting helpers."""

from __future__ import annotations

import calendar
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from babel import Locale
from babel.dates import format_date as babel_format_date
from babel.dates import format_datetime as babel_format_datetime
from babel.dates import format_interval, format_skeleton, format_timedelta
from babel.numbers import format_currency, format_decimal
from babel.support import Translations
from jinja2 import pass_context

SUPPORTED = ("en", "uk", "ru")
_LOCALES_DIR = Path(__file__).parent / "locales"


def researcher_today(time_zone: str, now: datetime | None = None) -> date:
    """Return today's date in the researcher's time zone, falling back to UTC for an unknown zone."""
    try:
        zone = ZoneInfo(time_zone)
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo("UTC")
    return (now or datetime.now(UTC)).astimezone(zone).date()


def month_bounds(today: date) -> tuple[date, date]:
    """Return the first and last day of the calendar month containing ``today``."""
    first = today.replace(day=1)
    last = first.replace(day=calendar.monthrange(today.year, today.month)[1])
    return first, last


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
def format_next_run(context: Any, value: Any) -> str:
    """Format a scheduled run without seconds, retaining its configured zone."""
    time_zone = context.get("time_zone", "UTC")
    try:
        zone = ZoneInfo(time_zone)
    except ZoneInfoNotFoundError:
        zone = ZoneInfo("UTC")
    rendered = babel_format_datetime(value, format="d MMM y, HH:mm", tzinfo=zone, locale=_locale(context))
    return f"{rendered} {zone.key}"


@pass_context
def format_date(context: Any, value: date | str) -> str:
    """Format a calendar date in the selected locale."""
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            return str(value)
    return str(babel_format_date(value, format="long", locale=_locale(context)))


@pass_context
def format_date_range(context: Any, start: str, end: str) -> str:
    """Format an ISO date range as one locale-aware, unbreakable heading value."""
    try:
        first, last = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError:
        return f"{start}–{end}"
    locale = _locale(context)
    if (first.year, first.month) == (last.year, last.month):
        return f"{first.day}–{last.day} {babel_format_date(last, format='MMMM y', locale=locale)}"
    return format_interval(first, last, skeleton="yMMMMd", locale=locale)


@pass_context
def format_month(context: Any, value: date) -> str:
    """Format a date as month and year using the interface locale."""
    return format_skeleton("yMMMM", value, locale=_locale(context))


@pass_context
def format_number(context: Any, value: Any) -> str:
    """Format a decimal value using the interface locale."""
    return format_decimal(value, locale=_locale(context))


def format_usd(value: Any, language: str) -> str:
    """The one USD format: cents from one cent up; sub-cent amounts keep four decimals, six if four read zero."""
    amount = Decimal(str(value))
    pattern = "#,##0.00"
    if Decimal(0) < abs(amount) < Decimal("0.01"):
        pattern = "#,##0.0000" if abs(amount).quantize(Decimal("0.0001")) > 0 else "#,##0.000000"
    return format_decimal(amount, format=pattern, locale=language if is_supported(language) else "en")


@pass_context
def format_usd_number(context: Any, value: Any) -> str:
    """Template filter for ``format_usd`` in the interface language."""
    return format_usd(value, _locale(context))


@pass_context
def format_money(context: Any, value: Any) -> str:
    """Format a USD amount using the interface locale."""
    amount = Decimal(str(value))
    pattern = "¤#,##0.0000" if Decimal(0) < abs(amount) < Decimal("0.01") else None
    return format_currency(amount, "USD", format=pattern, currency_digits=pattern is None, locale=_locale(context))


@pass_context
def format_relative(
    context: Any,
    value: Any,
    granularity: Literal["year", "month", "week", "day", "hour", "minute", "second"] = "second",
) -> str:
    """Format a timedelta relative to now using the interface locale."""
    return format_timedelta(value, granularity=granularity, add_direction=True, locale=_locale(context))


@pass_context
def format_duration(context: Any, value: timedelta) -> str:
    """Format a positive duration with its locale's short hour and minute units."""
    total_minutes = max(0, int(value.total_seconds() // 60))
    hours, minutes = divmod(total_minutes, 60)
    locale = _locale(context)
    if not hours:
        return format_timedelta(
            timedelta(minutes=minutes), granularity="minute", format="short", add_direction=True, locale=locale
        )
    hour_value = timedelta(hours=hours)
    hour_text = format_timedelta(hour_value, granularity="hour", format="short", locale=locale)
    directed_hours = format_timedelta(hour_value, granularity="hour", format="short", add_direction=True, locale=locale)
    if not minutes:
        return directed_hours
    minute_text = format_timedelta(timedelta(minutes=minutes), granularity="minute", format="short", locale=locale)
    return directed_hours.replace(hour_text, f"{hour_text} {minute_text}")
