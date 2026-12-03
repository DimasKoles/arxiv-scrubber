"""Application-owned Alembic migration entry point."""

from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from arxiv_scrubber.adapters.store.db import make_engine
from arxiv_scrubber.config import AppConfig

DATABASE_FILENAME = "arxiv_scrubber.sqlite3"


def _alembic_config(app_config: AppConfig) -> Config:
    config = Config(str(Path(__file__).parents[4] / "alembic.ini"))
    config.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    config.attributes["app_config"] = app_config
    return config


def _is_at_head(app_config: AppConfig, alembic_config: Config) -> bool:
    engine = make_engine(app_config.data_dir / DATABASE_FILENAME)
    try:
        with engine.connect() as connection:
            current = MigrationContext.configure(connection).get_current_revision()
    finally:
        engine.dispose()
    return current == ScriptDirectory.from_config(alembic_config).get_current_head()


def is_at_head(config: AppConfig) -> bool:
    """Return whether an existing application database has every migration."""
    database_path = config.data_dir / DATABASE_FILENAME
    if not database_path.exists():
        return False
    return _is_at_head(config, _alembic_config(config))


def wait_for_migrations(config: AppConfig, *, poll_interval: float = 5.0) -> None:
    """Wait until the web service has migrated the shared database to head."""
    while not is_at_head(config):
        time.sleep(poll_interval)


def _backup_database(data_dir: Path, database_path: Path) -> None:
    backup_dir = data_dir / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = backup_dir / f"arxiv_scrubber-{timestamp}.sqlite3"
    with sqlite3.connect(database_path) as source, sqlite3.connect(backup_path) as destination:
        source.backup(destination)
    backups = sorted(backup_dir.glob("arxiv_scrubber-*.sqlite3"), reverse=True)
    for stale_backup in backups[10:]:
        stale_backup.unlink()


def run_migrations(config: AppConfig) -> None:
    """Back up an older data file then upgrade it to the current Alembic head."""
    config.data_dir.mkdir(parents=True, exist_ok=True)
    database_path = config.data_dir / DATABASE_FILENAME
    alembic_config = _alembic_config(config)
    if database_path.exists() and not _is_at_head(config, alembic_config):
        _backup_database(config.data_dir, database_path)
    command.upgrade(alembic_config, "head")
