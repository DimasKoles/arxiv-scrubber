"""Alembic environment configured through the application's SQLite adapter."""

from __future__ import annotations

from alembic import context

from arxiv_scrubber.adapters.store.db import make_engine
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME
from arxiv_scrubber.adapters.store.models import Base
from arxiv_scrubber.config import AppConfig, load_config

config = context.config
target_metadata = Base.metadata


def _app_config() -> AppConfig:
    configured = config.attributes.get("app_config")
    if isinstance(configured, AppConfig):
        return configured
    return load_config()


def run_migrations_offline() -> None:
    """Run migrations in offline mode using the configured SQLite URL."""
    app_config = _app_config()
    context.configure(
        url=f"sqlite:///{app_config.data_dir / DATABASE_FILENAME}",
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations using a connection with sqlite-vec loaded.

    SQLite batch recreations drop and replace parent tables.  Disable foreign-key
    enforcement while they run so child rows survive the replacement, then
    verify the completed schema before restoring the normal connection setting.
    """
    app_config = _app_config()
    connectable = make_engine(app_config.data_dir / DATABASE_FILENAME)
    try:
        with connectable.connect() as connection:
            dbapi_connection = connection.connection.driver_connection
            if dbapi_connection is None:
                raise RuntimeError("SQLite migration connection is unavailable.")
            dbapi_connection.execute("PRAGMA foreign_keys=OFF")
            try:
                context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
                with context.begin_transaction():
                    context.run_migrations()
                violations = dbapi_connection.execute("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise RuntimeError(f"Foreign-key violations after migration: {violations!r}")
            finally:
                dbapi_connection.execute("PRAGMA foreign_keys=ON")
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
