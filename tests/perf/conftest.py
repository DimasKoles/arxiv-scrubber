"""Fixtures of the timing tests: the web fixtures plus the generated one-year dataset."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from sqlalchemy.orm import Session, sessionmaker

from tests.web.conftest import client, config, migrated_database, sessions, signed_in  # noqa: F401
from tests.web.web_helpers import add_working_connection

from .dataset import Dataset, generate


@pytest.fixture
def dataset(sessions: sessionmaker[Session], signed_in: object) -> Iterator[Dataset]:  # noqa: F811
    add_working_connection(sessions)
    with sessions() as session:
        yield generate(session, datetime.now(UTC).date())
