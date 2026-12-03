from __future__ import annotations

from decimal import Decimal

import pytest

from arxiv_scrubber.domain.budget import fits, micros_to_usd, usd_to_micros


@pytest.mark.parametrize(
    ("amount", "micros"),
    [(Decimal("0"), 0), (Decimal("2"), 2_000_000), (Decimal("0.000001"), 1), (Decimal("1.234567"), 1_234_567)],
)
def test_usd_micros_conversions(amount: Decimal, micros: int) -> None:
    assert usd_to_micros(amount) == micros
    assert micros_to_usd(micros) == amount


@pytest.mark.parametrize(
    ("committed", "estimate", "budget", "expected"),
    [(0, 1, 1, True), (900, 100, 1_000, True), (900, 101, 1_000, False)],
)
def test_fits_respects_the_hard_budget(committed: int, estimate: int, budget: int, expected: bool) -> None:
    assert fits(committed, estimate, budget) is expected
