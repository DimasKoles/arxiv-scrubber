"""Money conversion and budget-cap checks expressed in integer micros."""

from __future__ import annotations

from decimal import Decimal

_MICROS_PER_USD = Decimal("1000000")


def usd_to_micros(amount: Decimal) -> int:
    """Convert a decimal USD amount to integer millionths of a dollar."""
    return int(amount * _MICROS_PER_USD)


def micros_to_usd(amount: int) -> Decimal:
    """Convert integer millionths of a dollar to a decimal USD amount."""
    return Decimal(amount) / _MICROS_PER_USD


def fits(committed: int, estimate: int, budget: int) -> bool:
    """Whether reserving an estimate would stay at or below a hard budget."""
    return committed + estimate <= budget
