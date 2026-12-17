"""Persistence for provider price lists, kept separate from the LLM adapter."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.client import normalized_base_url
from arxiv_scrubber.adapters.store.models import ProviderPrice

PRICE_MAX_AGE = timedelta(days=7)


def save(session: Session, base_url: str, prices: dict[str, tuple[Decimal, Decimal]]) -> None:
    """Replace the saved list for the normalized endpoint using decimal strings, never binary floats."""
    encoded = json.dumps({model: [str(prompt), str(completion)] for model, (prompt, completion) in prices.items()})
    base_url = normalized_base_url(base_url)
    row = session.get(ProviderPrice, base_url)
    if row is None:
        session.add(ProviderPrice(base_url=base_url, prices=encoded, fetched_at=_now()))
    else:
        row.prices, row.fetched_at = encoded, _now()


def price(session: Session, base_url: str, model: str, *, now: datetime) -> tuple[Decimal, Decimal] | None:
    """Read a fresh stored price without making a provider request."""
    row = session.get(ProviderPrice, normalized_base_url(base_url))
    if row is None or _stale(row.fetched_at, now):
        return None
    try:
        pair = json.loads(row.prices).get(model.removeprefix("models/"))
        if not isinstance(pair, list) or len(pair) != 2:
            return None
        return Decimal(pair[0]), Decimal(pair[1])
    except (InvalidOperation, TypeError, ValueError):
        return None


def _stale(fetched_at: str, now: datetime) -> bool:
    try:
        fetched = datetime.strptime(fetched_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError:
        return True
    return now.astimezone(UTC) - fetched > PRICE_MAX_AGE


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
