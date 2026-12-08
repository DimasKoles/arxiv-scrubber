"""Validation and lifecycle rules for an initial review."""

from __future__ import annotations

from calendar import monthrange
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from arxiv_scrubber.domain.errors import ReviewInvalid
from arxiv_scrubber.domain.messages import Message


class ReviewStatus(StrEnum):
    """The permitted states of an initial review."""

    ESTIMATING = "estimating"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    RUNNING = "running"
    DONE = "done"
    LIMIT_REACHED = "limit_reached"
    FAILED = "failed"


_TRANSITIONS = {
    ReviewStatus.ESTIMATING: {ReviewStatus.AWAITING_CONFIRMATION},
    ReviewStatus.AWAITING_CONFIRMATION: {ReviewStatus.RUNNING},
    ReviewStatus.RUNNING: {ReviewStatus.DONE, ReviewStatus.LIMIT_REACHED, ReviewStatus.FAILED},
    ReviewStatus.DONE: set(),
    ReviewStatus.LIMIT_REACHED: set(),
    ReviewStatus.FAILED: set(),
}


def validate_period(start: date, end: date, today: date) -> None:
    """Require an ordered review period ending today or earlier within twelve months."""
    if end < start:
        raise ReviewInvalid(Message("review.period_invalid"))
    if end > today:
        raise ReviewInvalid(Message("review.period_future"))
    if end > _add_calendar_months(start, 12):
        raise ReviewInvalid(Message("review.period_too_long"))


def validate_limit(usd: Decimal | None) -> None:
    """Require a USD limit of at least one cent, representable to cents."""
    if usd is None:
        raise ReviewInvalid(Message("review.limit_required"))
    try:
        meets_minimum = usd >= Decimal("0.01")
        in_cents = usd == usd.quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        raise ReviewInvalid(Message("review.limit_positive")) from None
    if not meets_minimum:
        raise ReviewInvalid(Message("review.limit_minimum"))
    if not in_cents:
        raise ReviewInvalid(Message("review.limit_precision"))


def can_transition(current: ReviewStatus, next_status: ReviewStatus) -> bool:
    """Return whether a review lifecycle transition is permitted."""
    return next_status in _TRANSITIONS[current]


def _add_calendar_months(value: date, months: int) -> date:
    target_month = value.month - 1 + months
    year = value.year + target_month // 12
    month = target_month % 12 + 1
    return date(year, month, min(value.day, monthrange(year, month)[1]))
