from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from arxiv_scrubber.domain.errors import ReviewInvalid
from arxiv_scrubber.domain.review import ReviewStatus, can_transition, validate_limit, validate_period


@pytest.mark.parametrize(
    ("start", "end", "today"),
    [
        (date(2026, 1, 1), date(2026, 1, 1), date(2026, 1, 1)),
        (date(2025, 2, 28), date(2026, 2, 28), date(2026, 2, 28)),
    ],
)
def test_validate_period_allows_today_and_twelve_calendar_months(start: date, end: date, today: date) -> None:
    validate_period(start, end, today)


@pytest.mark.parametrize(
    ("start", "end", "today", "code"),
    [
        (date(2026, 2, 2), date(2026, 2, 1), date(2026, 2, 2), "review.period_invalid"),
        (date(2026, 2, 1), date(2026, 2, 3), date(2026, 2, 2), "review.period_future"),
        (date(2025, 1, 1), date(2026, 1, 2), date(2026, 2, 1), "review.period_too_long"),
    ],
)
def test_validate_period_explains_invalid_value(start: date, end: date, today: date, code: str) -> None:
    with pytest.raises(ReviewInvalid) as caught:
        validate_period(start, end, today)
    assert caught.value.message.code == code


@pytest.mark.parametrize("limit", [Decimal("0.01"), Decimal("100"), Decimal("1.20")])
def test_validate_limit_allows_positive_usd_with_at_most_two_decimals(limit: Decimal) -> None:
    validate_limit(limit)


@pytest.mark.parametrize(
    ("limit", "code"),
    [
        (None, "review.limit_required"),
        (Decimal("0"), "review.limit_positive"),
        (Decimal("-1"), "review.limit_positive"),
        (Decimal("1.001"), "review.limit_precision"),
    ],
)
def test_validate_limit_explains_invalid_value(limit: Decimal | None, code: str) -> None:
    with pytest.raises(ReviewInvalid) as caught:
        validate_limit(limit)
    assert caught.value.message.code == code


def test_review_status_transitions_follow_the_review_lifecycle() -> None:
    assert can_transition(ReviewStatus.ESTIMATING, ReviewStatus.AWAITING_CONFIRMATION)
    assert can_transition(ReviewStatus.AWAITING_CONFIRMATION, ReviewStatus.RUNNING)
    assert can_transition(ReviewStatus.RUNNING, ReviewStatus.DONE)
    assert can_transition(ReviewStatus.RUNNING, ReviewStatus.LIMIT_REACHED)
    assert can_transition(ReviewStatus.RUNNING, ReviewStatus.FAILED)
    assert not can_transition(ReviewStatus.DONE, ReviewStatus.RUNNING)
