"""Shared fixtures for web tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.web.app import create_app

from .web_helpers import complete_setup


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return AppConfig(data_dir=tmp_path, secret_key="test-secret")  # noqa: S106


@pytest.fixture
def sessions(config: AppConfig) -> Iterator[sessionmaker[Session]]:
    from arxiv_scrubber.adapters.store.migrate import run_migrations

    run_migrations(config)
    engine = make_engine(config.data_dir / DATABASE_FILENAME)
    yield session_factory(engine)
    engine.dispose()


@pytest.fixture
def client(config: AppConfig, sessions: sessionmaker[Session]) -> TestClient:
    return TestClient(create_app(config, session_factory=sessions), follow_redirects=False)


@pytest.fixture
def signed_in(client: TestClient) -> TestClient:
    complete_setup(client)
    return client


@pytest.fixture
def account(client: TestClient) -> TestClient:
    """A client with an existing account and no session."""
    complete_setup(client)
    client.cookies.clear()
    return client
