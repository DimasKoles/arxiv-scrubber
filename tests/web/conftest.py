"""Shared fixtures for web tests."""

from __future__ import annotations

import sqlite3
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


@pytest.fixture(scope="session")
def migrated_database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from arxiv_scrubber.adapters.store.migrate import run_migrations

    data_dir = tmp_path_factory.mktemp("migrated_database")
    config = AppConfig(data_dir=data_dir, secret_key="test-secret")  # noqa: S106
    run_migrations(config)
    return data_dir / DATABASE_FILENAME


@pytest.fixture
def sessions(config: AppConfig, migrated_database: Path) -> Iterator[sessionmaker[Session]]:
    database_path = config.data_dir / DATABASE_FILENAME
    with sqlite3.connect(migrated_database) as source, sqlite3.connect(database_path) as destination:
        source.backup(destination)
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
