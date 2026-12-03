from __future__ import annotations

from datetime import date

import pytest

from arxiv_scrubber.domain.errors import InvalidPeriod, PeriodTooLong
from arxiv_scrubber.domain.search import validate_period


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (date(2026, 1, 1), date(2027, 1, 1)),
        (date(2024, 2, 29), date(2025, 2, 28)),
        (date(2026, 4, 2), date(2026, 4, 2)),
    ],
)
def test_validate_period_allows_up_to_twelve_calendar_months(start: date, end: date) -> None:
    validate_period(start, end)


def test_validate_period_rejects_a_period_longer_than_twelve_months() -> None:
    with pytest.raises(PeriodTooLong) as caught:
        validate_period(date(2026, 1, 1), date(2027, 1, 2))
    assert caught.value.message.code == "search.period_too_long"


def test_validate_period_rejects_an_end_before_the_start() -> None:
    with pytest.raises(InvalidPeriod) as caught:
        validate_period(date(2026, 1, 2), date(2026, 1, 1))
    assert caught.value.message.code == "search.period_invalid"
