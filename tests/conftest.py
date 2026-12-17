"""Shared test fixtures."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime

import pytest
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm import client
from arxiv_scrubber.adapters.store.models import Action
from arxiv_scrubber.services.actions import open_action as _open_action


@pytest.fixture(autouse=True)
def _fresh_price_caches() -> Iterator[None]:
    """Keep the process-wide provider price cache from leaking between tests."""
    client._PRICE_CACHES.clear()
    client.set_price_writer(None)
    yield
    client._PRICE_CACHES.clear()
    client.set_price_writer(None)


@pytest.fixture
def open_action() -> Callable[[Session], Action]:
    """Open a tool action for tests that exercise paid work."""

    def _open(session: Session) -> Action:
        return _open_action(session, "evaluation", "tool", now=datetime.now(UTC))

    return _open
