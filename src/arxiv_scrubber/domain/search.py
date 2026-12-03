"""Validation rules for on-demand arXiv search periods."""

from __future__ import annotations

from calendar import monthrange
from datetime import date

from arxiv_scrubber.domain.errors import InvalidPeriod, PeriodTooLong
from arxiv_scrubber.domain.messages import Message


def validate_period(start: date, end: date) -> None:
    """Require a non-negative period of no more than twelve calendar months."""
    if end < start:
        raise InvalidPeriod(Message("search.period_invalid"))
    if end > _add_calendar_months(start, 12):
        raise PeriodTooLong(Message("search.period_too_long"))


def _add_calendar_months(value: date, months: int) -> date:
    """Add whole calendar months, clamping a month-end to its target month."""
    target_month = value.month - 1 + months
    year = value.year + target_month // 12
    month = target_month % 12 + 1
    return date(year, month, min(value.day, monthrange(year, month)[1]))
