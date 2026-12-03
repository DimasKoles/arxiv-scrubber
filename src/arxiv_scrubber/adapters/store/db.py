"""SQLite engine and session helpers for the application data file."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import sqlite_vec  # type: ignore[import-untyped]
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker


def make_engine(db_path: Path) -> Engine:
    """Create an engine whose every connection has SQLite invariants enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")

    @event.listens_for(engine, "connect")
    def _configure_connection(connection: sqlite3.Connection, _: object) -> None:
        try:
            connection.enable_load_extension(True)
            sqlite_vec.load(connection)
        except (AttributeError, sqlite3.Error) as error:
            raise RuntimeError("Unable to load the sqlite-vec extension") from error
        finally:
            connection.enable_load_extension(False)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")

    return engine


def session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return sessions that keep loaded objects usable after a commit."""
    return sessionmaker(bind=engine, class_=Session, expire_on_commit=False)


def utcnow_iso() -> str:
    """Return the current UTC timestamp in the application's storage format."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
