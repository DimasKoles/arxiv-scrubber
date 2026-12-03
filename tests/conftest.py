"""Shared test fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from arxiv_scrubber.adapters.llm import client


@pytest.fixture(autouse=True)
def _fresh_price_caches() -> Iterator[None]:
    """Keep the process-wide provider price cache from leaking between tests."""
    client._PRICE_CACHES.clear()
    yield
    client._PRICE_CACHES.clear()
