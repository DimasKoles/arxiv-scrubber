"""Integration tests for the SQLite schema migrations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from arxiv_scrubber.adapters.store import migrate
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.vectors import get_vectors, nearest, upsert_vector
from arxiv_scrubber.config import AppConfig

REGULAR_TABLES = {
    "researchers",
    "settings",
    "signin_attempts",
    "profile_categories",
    "profile_topics",
    "profile_method_categories",
    "arxiv_categories",
    "claims",
    "announcements",
    "papers",
    "paper_versions",
    "paper_texts",
    "announcement_papers",
    "searches",
    "reviews",
    "screenings",
    "judgements",
    "verdicts",
    "feedback",
    "missed_reports",
    "imports",
    "import_items",
    "drafts",
    "proposals",
    "jobs",
    "spend_entries",
    "ai_connections",
    "role_bindings",
    "draft_consents",
    "role_backups",
    "role_switches",
    "provider_prices",
}
VECTOR_TABLES = {"vec_profile_items", "vec_papers"}


def _alembic_config(app_config: AppConfig) -> Config:
    """Configure Alembic to use an isolated test data directory."""
    config = Config(str(Path(__file__).parents[2] / "alembic.ini"))
    config.attributes["app_config"] = app_config
    return config


def _table_names(path: Path) -> set[str]:
    with sqlite3.connect(path) as connection:
        return {
            name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
        }


def test_upgrade_creates_schema_and_is_idempotent(tmp_path: Path) -> None:
    """A new data directory receives every regular and vector table once."""
    app_config = AppConfig(data_dir=tmp_path)

    run_migrations(app_config)
    database_path = tmp_path / DATABASE_FILENAME
    first_tables = _table_names(database_path)
    run_migrations(app_config)

    assert REGULAR_TABLES <= first_tables
    assert VECTOR_TABLES <= first_tables
    assert _table_names(database_path) == first_tables
    assert not (tmp_path / "backups").exists()


def test_upgrade_of_current_file_does_not_create_a_backup(tmp_path: Path) -> None:
    """An existing database at head remains in place without a backup."""
    app_config = AppConfig(data_dir=tmp_path)
    run_migrations(app_config)

    run_migrations(app_config)

    assert (tmp_path / DATABASE_FILENAME).exists()
    assert not (tmp_path / "backups").exists()


def test_worker_migration_wait_polls_until_database_is_at_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker started first waits for the web service to finish migrations."""
    checks = iter((False, False, True))
    sleeps: list[float] = []
    monkeypatch.setattr(migrate, "is_at_head", lambda _: next(checks))
    monkeypatch.setattr(migrate.time, "sleep", sleeps.append)

    migrate.wait_for_migrations(AppConfig(data_dir=tmp_path))

    assert sleeps == [5.0, 5.0]


def test_worker_migration_check_handles_missing_older_and_current_databases(tmp_path: Path) -> None:
    """Workers wait for absent or old schemas and proceed only at Alembic head."""
    app_config = AppConfig(data_dir=tmp_path)

    assert not migrate.is_at_head(app_config)

    command.upgrade(_alembic_config(app_config), "0001")
    assert not migrate.is_at_head(app_config)

    run_migrations(app_config)
    assert migrate.is_at_head(app_config)


def test_migrations_find_their_script_directory_outside_the_repository(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Application migrations use the package path rather than the current directory."""
    data_dir = tmp_path / "data"
    monkeypatch.chdir(tmp_path)

    run_migrations(AppConfig(data_dir=data_dir))

    assert REGULAR_TABLES <= _table_names(data_dir / DATABASE_FILENAME)


def test_engine_reports_an_unavailable_sqlite_vec_extension(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Unsupported extension loading has one predictable application error."""

    def _fail(_: sqlite3.Connection) -> None:
        raise AttributeError("extension loading unavailable")

    monkeypatch.setattr("arxiv_scrubber.adapters.store.db.sqlite_vec.load", _fail)
    engine = make_engine(tmp_path / DATABASE_FILENAME)
    try:
        with pytest.raises(RuntimeError, match="sqlite-vec"):
            engine.connect()
    finally:
        engine.dispose()


def test_downgrade_base_removes_application_tables(tmp_path: Path) -> None:
    """All application tables disappear when Alembic is downgraded to base."""
    app_config = AppConfig(data_dir=tmp_path)
    run_migrations(app_config)

    command.downgrade(_alembic_config(app_config), "base")

    assert not (REGULAR_TABLES | VECTOR_TABLES) & _table_names(tmp_path / DATABASE_FILENAME)


def test_upgrade_from_older_file_creates_a_sqlite_backup(tmp_path: Path) -> None:
    """A migration from an older revision copies the original database first."""
    app_config = AppConfig(data_dir=tmp_path)
    command.upgrade(_alembic_config(app_config), "0001")

    run_migrations(app_config)

    backups = list((tmp_path / "backups").glob("arxiv_scrubber-*.sqlite3"))
    assert len(backups) == 1
    assert "researchers" in _table_names(backups[0])
    assert "jobs" not in _table_names(backups[0])


def test_profile_methods_migration_upgrades_and_downgrades_a_populated_file(tmp_path: Path) -> None:
    """0007 rebuilds the changed checks and its downgrade removes only new data."""
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0006")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO researchers (id, username, password_hash, created_at) VALUES (1, 'r', 'hash', 'now');
            INSERT INTO imports (status, created_at) VALUES ('ready', 'now');
            INSERT INTO profile_categories (category, created_at) VALUES ('astro-ph.CO', 'now');
            INSERT INTO profile_topics (kind, text, created_at, updated_at) VALUES ('topic', 'CMB', 'now', 'now');
            INSERT INTO proposals (import_id, kind, text, status, created_at)
            VALUES (1, 'topic', 'CMB', 'proposed', 'now');
            """
        )
    command.upgrade(config, "0007")
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO profile_topics (kind, text, created_at, updated_at)
            VALUES ('method', 'Bayesian inference', 'now', 'now');
            INSERT INTO profile_method_categories (category, created_at) VALUES ('stat.ML', 'now');
            INSERT INTO proposals (import_id, kind, text, status, created_at)
            VALUES (1, 'method', 'Bayesian inference', 'proposed', 'now');
            UPDATE researchers SET methods_disclosure_ack_at = 'now' WHERE id = 1;
            """
        )
        acknowledgement = connection.execute(
            "SELECT methods_disclosure_ack_at FROM researchers WHERE id = 1"
        ).fetchone()
        assert acknowledgement == ("now",)
    command.downgrade(config, "0006")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT kind, text FROM profile_topics").fetchall() == [("topic", "CMB")]
        assert connection.execute("SELECT kind, text FROM proposals").fetchall() == [("topic", "CMB")]
        assert "profile_method_categories" not in _table_names(database_path)
        columns = {column[1] for column in connection.execute("PRAGMA table_info(researchers)")}
        assert "methods_disclosure_ack_at" not in columns


def test_review_migration_upgrades_and_downgrades_a_populated_file(tmp_path: Path) -> None:
    """0008 preserves existing rows and removes only review-specific data on downgrade."""
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0007")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO announcements (announce_date, category, status, attempts, created_at)
            VALUES ('2026-01-01', 'astro-ph.CO', 'pending', 0, 'now');
            INSERT INTO papers (arxiv_id, latest_version, title, abstract, authors, categories, created_at, updated_at)
            VALUES ('2601.00001', 1, 'title', 'abstract', '[]', '[]', 'now', 'now');
            INSERT INTO paper_versions (paper_id, version, created_at) VALUES (1, 1, 'now');
            INSERT INTO screenings
                (paper_id, announcement_id, paper_version, rank_similarity, status, created_at, updated_at)
            VALUES (1, 1, 1, 0.5, 'ranked', 'now', 'now');
            INSERT INTO feedback (screening_id, paper_id, mark, created_at)
            VALUES (1, 1, 'relevant', 'now');
            INSERT INTO jobs (type, payload, status, attempts, max_attempts, next_run_at, created_at)
            VALUES ('screen', '{}', 'queued', 0, 1, 'now', 'now');
            INSERT INTO spend_entries (day, stage, job_id, model, reserved_micros, status, created_at)
            VALUES ('2026-01-01', 'screen', 1, 'model', 1, 'reserved', 'now');
            """
        )

    command.upgrade(config, "0008")
    with sqlite3.connect(database_path) as connection:
        feedback = connection.execute("SELECT screening_id, paper_id, mark FROM feedback").fetchall()
        assert feedback == [(1, 1, "relevant")]
        connection.executescript(
            """
            INSERT INTO reviews (period_start, period_end, status, limit_micros, created_at)
            VALUES ('2026-01-01', '2026-01-01', 'running', 100, 'now');
            INSERT INTO screenings
                (paper_id, review_id, paper_version, rank_similarity, topic_score, method_score, relation, grp,
                 reason, status, created_at, updated_at)
            VALUES (1, 1, 1, 0.5, 80, 10, 'same_problem', 'direct', 'reason', 'scored', 'now', 'now');
            INSERT INTO judgements
                (paper_version_id, profile_fingerprint, topic_score, method_score, relation, reason, full_text_read,
                 created_at)
            VALUES (1, 'fingerprint', 80, 10, 'same_problem', 'reason', 0, 'now');
            INSERT INTO spend_entries
                (day, stage, review_id, model, reserved_micros, status, created_at)
            VALUES ('2026-01-01', 'judge', 1, 'model', 10, 'reserved', 'now');
            """
        )
        existing = connection.execute("SELECT full_text_read FROM screenings WHERE announcement_id = 1").fetchone()
        assert existing == (0,)
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO screenings "
                "(paper_id, announcement_id, review_id, paper_version, rank_similarity, "
                "status, created_at, updated_at) "
                "VALUES (1, 1, 1, 1, 0.5, 'ranked', 'now', 'now')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO screenings (paper_id, paper_version, rank_similarity, status, created_at, updated_at) "
                "VALUES (1, 1, 0.5, 'ranked', 'now', 'now')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO screenings "
                "(paper_id, review_id, paper_version, rank_similarity, status, created_at, updated_at) "
                "VALUES (1, 1, 1, 0.5, 'ranked', 'now', 'now')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO reviews (period_start, period_end, status, limit_micros, created_at) "
                "VALUES ('2026-01-01', '2026-01-01', 'invalid', 100, 'now')"
            )

    command.downgrade(config, "0007")
    with sqlite3.connect(database_path) as connection:
        assert "reviews" not in _table_names(database_path)
        assert "judgements" not in _table_names(database_path)
        columns = {column[1] for column in connection.execute("PRAGMA table_info(screenings)")}
        assert {"review_id", "topic_score", "method_score", "relation", "grp", "full_text_read"}.isdisjoint(columns)
        assert connection.execute("SELECT count(*) FROM screenings").fetchone() == (1,)
        feedback = connection.execute("SELECT screening_id, paper_id, mark FROM feedback").fetchall()
        assert feedback == [(1, 1, "relevant")]
        spend_columns = {column[1] for column in connection.execute("PRAGMA table_info(spend_entries)")}
        assert "review_id" not in spend_columns
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO spend_entries (day, stage, model, reserved_micros, status, created_at) "
                "VALUES ('2026-01-01', 'judge', 'model', 1, 'reserved', 'now')"
            )


def test_review_job_types_migration_keeps_jobs_and_downgrades(tmp_path: Path) -> None:
    """0009 admits the review job types, keeps jobs and their idempotency index, and drops them on downgrade."""
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0008")
    database_path = tmp_path / DATABASE_FILENAME
    insert = (
        "INSERT INTO jobs (type, payload, idempotency_key, status, attempts, max_attempts, next_run_at, created_at) "
        "VALUES (?, '{}', ?, 'queued', 0, 1, 'now', 'now')"
    )
    with sqlite3.connect(database_path) as connection:
        connection.execute(insert, ("screen", "screen:1"))
        connection.execute(
            "INSERT INTO spend_entries (day, stage, job_id, model, reserved_micros, status, created_at) "
            "VALUES ('2026-01-01', 'screen', 1, 'model', 1, 'reserved', 'now')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(insert, ("review_run", "review_run:1"))

    command.upgrade(config, "0009")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT type, idempotency_key FROM jobs").fetchall() == [("screen", "screen:1")]
        assert connection.execute("SELECT job_id FROM spend_entries").fetchall() == [(1,)]
        connection.execute(insert, ("review_run", "review_run:1"))
        connection.execute(insert, ("review_estimate", "review_estimate:1"))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(insert, ("review_run", "review_run:1"))

    command.downgrade(config, "0008")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT type FROM jobs").fetchall() == [("screen",)]
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(insert, ("review_run", "review_run:2"))


def test_ai_connections_migrations_preserve_a_configured_install_and_downgrade(tmp_path: Path) -> None:
    """0010/0011 migrate existing provider, role, consent, and job state losslessly."""
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0009")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO settings (
                id, daily_budget_micros, provider_base_url, provider_api_key, model_screen, model_analyse,
                model_extract, top_n, analysis_threshold, embedding_model, profile_revision, updated_at
            ) VALUES (
                1, 100, 'https://openrouter.ai/api/v1', 'secret-key', 'screen', 'analyse', 'extract',
                40, 70, 'embed', 0, 'now'
            );
            INSERT INTO drafts (filename, stored_path, size_bytes, consent_at, status, created_at)
            VALUES ('draft.txt', 'draft.txt', 10, '2026-01-01T00:00:00Z', 'done', 'now');
            INSERT INTO jobs (type, payload, status, attempts, max_attempts, next_run_at, created_at)
            VALUES ('screen', '{}', 'queued', 2, 5, 'now', 'now');
            """
        )

    command.upgrade(config, "0011")
    with sqlite3.connect(database_path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        assert connection.execute(
            "SELECT kind, preset, base_url, api_key, cost_class, status FROM ai_connections"
        ).fetchall() == [("api", "openrouter", None, "secret-key", "priced", "working")]
        assert connection.execute("SELECT provider_api_key FROM settings").fetchone() == (None,)
        assert connection.execute("SELECT role, model FROM role_bindings ORDER BY role").fetchall() == [
            ("judging", "screen"),
            ("judging_analysis", "analyse"),
            ("reading", "extract"),
        ]
        assert connection.execute("SELECT draft_id, connection_id, consented_at FROM draft_consents").fetchall() == [
            (1, 1, "2026-01-01T00:00:00Z")
        ]
        assert connection.execute("SELECT paused_reason, scheduled_for FROM jobs").fetchall() == [(None, None)]
        assert connection.execute("SELECT run_times, time_zone FROM settings").fetchone() == ('["05:30"]', "UTC")

    command.downgrade(config, "0009")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT provider_base_url, provider_api_key, model_screen, model_analyse, model_extract FROM settings"
        ).fetchone() == ("https://openrouter.ai/api/v1", "secret-key", "screen", "analyse", "extract")
        assert {"ai_connections", "role_bindings", "draft_consents"}.isdisjoint(_table_names(database_path))
        job_columns = {column[1] for column in connection.execute("PRAGMA table_info(jobs)")}
        assert {"paused_reason", "scheduled_for"}.isdisjoint(job_columns)


def test_ai_connections_migration_leaves_an_unconfigured_install_empty(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0009")

    command.upgrade(config, "0010")

    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT count(*) FROM ai_connections").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM role_bindings").fetchone() == (0,)


def test_missing_connection_pauses_are_migrated_from_signed_out(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0019")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "INSERT INTO jobs (type, payload, status, attempts, max_attempts, next_run_at, paused_reason, created_at) "
            "VALUES ('screen', '{}', 'queued', 0, 5, 'now', 'signed_out', 'now')"
        )

    command.upgrade(config, "0020")

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT paused_reason FROM jobs").fetchone() == ("model_unavailable",)


def test_i18n_migration_adds_validated_preferences_and_downgrades(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0011")
    database_path = tmp_path / DATABASE_FILENAME

    command.upgrade(config, "0012")
    with sqlite3.connect(database_path) as connection:
        columns = {column[1]: column for column in connection.execute("PRAGMA table_info(settings)")}
        assert columns["explanations_follow_ui"][4] == "0"
        connection.execute(
            "INSERT INTO researchers (id, username, password_hash, ui_language, created_at) "
            "VALUES (1, 'researcher', 'hash', 'uk', 'now')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO researchers (id, username, password_hash, ui_language, created_at) "
                "VALUES (2, 'other', 'hash', 'de', 'now')"
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO researchers (id, username, password_hash, ui_language, created_at) "
                "VALUES (2, 'other', 'hash', 'uk', 'now')"
            )
        connection.execute("INSERT INTO settings (id, updated_at) VALUES (1, 'now')")
        for query in (
            "UPDATE settings SET daily_budget_micros = -1 WHERE id = 1",
            "UPDATE settings SET top_n = 501 WHERE id = 1",
            "UPDATE settings SET analysis_threshold = 101 WHERE id = 1",
        ):
            with pytest.raises(sqlite3.IntegrityError):
                connection.execute(query)

    command.downgrade(config, "0011")
    with sqlite3.connect(database_path) as connection:
        researcher_columns = {column[1] for column in connection.execute("PRAGMA table_info(researchers)")}
        settings_columns = {column[1] for column in connection.execute("PRAGMA table_info(settings)")}
        assert "ui_language" not in researcher_columns
        assert "explanations_follow_ui" not in settings_columns
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO researchers (id, username, password_hash, created_at) VALUES (2, 'other', 'hash', 'now')"
            )
        for query in (
            "UPDATE settings SET daily_budget_micros = -1 WHERE id = 1",
            "UPDATE settings SET top_n = 501 WHERE id = 1",
            "UPDATE settings SET analysis_threshold = 101 WHERE id = 1",
        ):
            with pytest.raises(sqlite3.IntegrityError):
                connection.execute(query)


def test_ai_connections_migration_classifies_local_endpoint_as_free_without_analysis_override(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0009")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO settings (
                id, daily_budget_micros, provider_base_url, model_screen, model_analyse, model_extract,
                top_n, analysis_threshold, embedding_model, profile_revision, updated_at
            ) VALUES (1, 100, 'http://localhost:8000/v1', 'judge', 'judge', 'read', 40, 70, 'embed', 0, 'now')
            """
        )

    command.upgrade(config, "0010")

    with sqlite3.connect(database_path) as connection:
        connection_row = connection.execute("SELECT preset, cost_class FROM ai_connections").fetchall()
        assert connection_row == [("compatible", "free")]
        assert connection.execute("SELECT role, model FROM role_bindings ORDER BY role").fetchall() == [
            ("judging", "judge"),
            ("reading", "read"),
        ]


def test_gemini_pro_model_migration_rebinds_judging_and_analysis_overrides(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0013")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO ai_connections (kind, preset, label, status, created_at)
            VALUES
                ('api', 'gemini', 'Default Gemini', 'working', 'now'),
                ('api', 'gemini', 'Custom Gemini', 'working', 'now'),
                ('api', 'openai', 'OpenAI', 'working', 'now');
            INSERT INTO role_bindings (role, connection_id, model, evaluated)
            VALUES
                ('judging', 1, 'gemini-2.5-pro', 0),
                ('judging_analysis', 1, 'gemini-2.5-pro', 0),
                ('reading', 3, 'gemini-2.5-pro', 0);
            """
        )

    command.upgrade(config, "0014")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT role, model FROM role_bindings ORDER BY role").fetchall() == [
            ("judging", "gemini-2.5-flash"),
            ("judging_analysis", "gemini-2.5-flash"),
            ("reading", "gemini-2.5-pro"),
        ]


def test_upgrade_retains_only_the_ten_newest_backups(tmp_path: Path) -> None:
    """Creating a backup prunes older snapshots after a successful migration."""
    app_config = AppConfig(data_dir=tmp_path)
    command.upgrade(_alembic_config(app_config), "0001")
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    old_backups = [backup_dir / f"arxiv_scrubber-20000101T0000{number:02d}Z.sqlite3" for number in range(11)]
    for backup in old_backups:
        backup.touch()

    run_migrations(app_config)

    backups = sorted(backup_dir.glob("arxiv_scrubber-*.sqlite3"), reverse=True)
    assert len(backups) == 10
    assert old_backups[0] not in backups
    assert old_backups[1] not in backups


def test_verdict_requires_quote_for_substantive_verdict(tmp_path: Path) -> None:
    """The database CHECK prevents unsupported substantive verdicts."""
    app_config = AppConfig(data_dir=tmp_path)
    run_migrations(app_config)
    engine = make_engine(tmp_path / DATABASE_FILENAME)

    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO papers (
                    arxiv_id, latest_version, title, abstract, authors, categories, created_at, updated_at
                ) VALUES (
                    'x', 1, 'title', 'abstract', '[]', '[]', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO paper_versions (paper_id, version, created_at)
                VALUES (1, 1, '2026-01-01T00:00:00Z')
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO claims (text, source, created_at, updated_at)
                VALUES ('claim', 'manual', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
                """
            )
        )
        with pytest.raises(IntegrityError):
            connection.execute(
                text(
                    """
                    INSERT INTO verdicts (paper_version_id, claim_id, verdict, model, created_at)
                    VALUES (1, 1, 'supports', 'test', '2026-01-01T00:00:00Z')
                    """
                )
            )


def test_vectors_round_trip_by_distance(tmp_path: Path) -> None:
    """sqlite-vec stores embeddings and orders nearest-neighbour results."""
    app_config = AppConfig(data_dir=tmp_path)
    run_migrations(app_config)
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))

    with sessions.begin() as session:
        upsert_vector(session, "vec_profile_items", "topic", [0.0] * 384)
        upsert_vector(session, "vec_profile_items", "keyword", [1.0] * 384)
        result = nearest(session, "vec_profile_items", [0.0] * 384, 1)

    assert result == [("topic", 0.0)]


def test_upserting_an_existing_vector_replaces_it(tmp_path: Path) -> None:
    """sqlite-vec vec0 tables reject INSERT OR REPLACE, so a second upsert of a key must still succeed (ARXI-170)."""
    app_config = AppConfig(data_dir=tmp_path)
    run_migrations(app_config)
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))

    with sessions.begin() as session:
        upsert_vector(session, "vec_papers", 65, [1.0] * 384)
        upsert_vector(session, "vec_papers", 65, [0.0] * 384)  # a replaced paper is embedded again
        upsert_vector(session, "vec_profile_items", "topic:1", [1.0] * 384)
        upsert_vector(session, "vec_profile_items", "topic:1", [0.0] * 384)

    with sessions.begin() as session:
        assert get_vectors(session, "vec_papers", [65]) == {65: [0.0] * 384}
        assert get_vectors(session, "vec_profile_items", ["topic:1"]) == {"topic:1": [0.0] * 384}


def test_arxiv_categories_migration_seeds_the_snapshot_and_downgrades(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0016")
    database_path = tmp_path / DATABASE_FILENAME

    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT count(*) FROM arxiv_categories WHERE source = 'bundled'").fetchone() == (155,)
        assert connection.execute(
            "SELECT name, group_name FROM arxiv_categories WHERE code = 'stat.ME'"
        ).fetchone() == (
            "Methodology",
            "Statistics",
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO arxiv_categories (code, name, group_name, source, updated_at) "
                "VALUES ('a', 'a', 'a', 'x', 'now')"
            )
        assert "categories_synced_at" in {column[1] for column in connection.execute("PRAGMA table_info(settings)")}

    command.downgrade(config, "0015")
    with sqlite3.connect(database_path) as connection:
        assert "arxiv_categories" not in _table_names(database_path)
        assert "categories_synced_at" not in {column[1] for column in connection.execute("PRAGMA table_info(settings)")}


def _index_columns(connection: sqlite3.Connection, table: str) -> list[list[str]]:
    """Column lists of every index on the table."""
    return [
        [column[2] for column in connection.execute(f"PRAGMA index_info({name})")]
        for _, name, *_ in connection.execute(f"PRAGMA index_list({table})")
    ]


def test_matched_method_migration_adds_columns_and_indexes_and_downgrades(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0016")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO papers (arxiv_id, latest_version, title, abstract, authors, categories, created_at, updated_at)
            VALUES ('2601.00001', 1, 'title', 'abstract', '[]', '[]', 'now', 'now');
            INSERT INTO paper_versions (paper_id, version, created_at) VALUES (1, 1, 'now');
            INSERT INTO reviews (period_start, period_end, status, limit_micros, created_at)
            VALUES ('2026-01-01', '2026-01-01', 'running', 100, 'now');
            INSERT INTO screenings
                (paper_id, review_id, paper_version, rank_similarity, grp, status, created_at, updated_at)
            VALUES (1, 1, 1, 0.5, 'direct', 'scored', 'now', 'now');
            INSERT INTO judgements
                (paper_version_id, profile_fingerprint, topic_score, method_score, relation, reason, full_text_read,
                 created_at)
            VALUES (1, 'fingerprint', 10, 80, 'studies_method', 'reason', 0, 'now');
            """
        )

    command.upgrade(config, "head")
    with sqlite3.connect(database_path) as connection:
        for table in ("judgements", "screenings"):
            columns = {column[1]: column for column in connection.execute(f"PRAGMA table_info({table})")}
            assert columns["matched_method"][2] == "TEXT"
            assert columns["matched_method"][3] == 0
            assert connection.execute(f"SELECT matched_method FROM {table}").fetchall() == [(None,)]  # noqa: S608
        # (table, leading columns) pairs the overview reads rely on; three come from the staged schema.
        for table, columns in (
            ("verdicts", ["claim_id"]),
            ("feedback", ["verdict_id"]),
            ("screenings", ["paper_id", "grp"]),
            ("announcement_papers", ["paper_id"]),
        ):
            assert columns in _index_columns(connection, table)

    command.downgrade(config, "0016")
    with sqlite3.connect(database_path) as connection:
        for table in ("judgements", "screenings"):
            assert "matched_method" not in {column[1] for column in connection.execute(f"PRAGMA table_info({table})")}
            assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (1,)  # noqa: S608
        assert ["paper_id", "grp"] not in _index_columns(connection, "screenings")
        assert ["claim_id"] in _index_columns(connection, "verdicts")


def test_overview_latest_screening_index_upgrades_and_downgrades(tmp_path: Path) -> None:
    """0019 orders each paper's screenings for the overview's latest-version window."""
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0018")
    database_path = tmp_path / DATABASE_FILENAME

    command.upgrade(config, "head")
    with sqlite3.connect(database_path) as connection:
        assert ["paper_id", "paper_version", "id"] in _index_columns(connection, "screenings")

    command.downgrade(config, "0018")
    with sqlite3.connect(database_path) as connection:
        assert ["paper_id", "paper_version", "id"] not in _index_columns(connection, "screenings")


def test_paper_questions_migration_widens_checks_backfills_limit_and_round_trips(tmp_path: Path) -> None:
    """0021 allows the answering role and answer stage, keeps rows, and backfills the question limit."""
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0020")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO settings (id, daily_budget_micros, top_n, analysis_threshold, embedding_model,
                profile_revision, updated_at) VALUES (1, 100000, 40, 70, 'embed', 0, 'now');
            INSERT INTO ai_connections (kind, preset, label, cost_class, status, created_at)
            VALUES ('api', 'openrouter', 'OR', 'priced', 'working', 'now');
            INSERT INTO role_bindings (role, connection_id, model, evaluated) VALUES ('reading', 1, 'reader', 0);
            INSERT INTO role_backups (role, position, connection_id, model, allow_paid)
            VALUES ('judging', 1, 1, 'backup', 0);
            INSERT INTO spend_entries (day, stage, model, reserved_micros, actual_micros, status, created_at)
            VALUES ('2026-01-01', 'screen', 'm', 10, 5, 'settled', 'now'),
                   ('2026-01-01', 'judge', 'm', 10, 5, 'settled', 'now');
            """
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO role_bindings (role, connection_id, model, evaluated) VALUES ('answering', 1, 'm', 0)"
            )

    command.upgrade(config, "0021")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT question_limit_micros FROM settings").fetchone() == (100000,)
        assert connection.execute("SELECT role, model FROM role_bindings").fetchall() == [("reading", "reader")]
        assert connection.execute("SELECT role, model FROM role_backups").fetchall() == [("judging", "backup")]
        assert connection.execute("SELECT stage FROM spend_entries ORDER BY id").fetchall() == [("screen",), ("judge",)]
        connection.execute(
            "INSERT INTO role_bindings (role, connection_id, model, evaluated) VALUES ('answering', 1, 'm', 0)"
        )
        connection.execute(
            "INSERT INTO role_backups (role, position, connection_id, model, allow_paid) "
            "VALUES ('answering', 1, 1, 'b', 0)"
        )
        connection.execute(
            "INSERT INTO spend_entries (day, stage, model, reserved_micros, actual_micros, status, created_at) "
            "VALUES ('2026-01-01', 'answer', 'm', 1, 1, 'settled', 'now')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO role_bindings (role, connection_id, model, evaluated) VALUES ('bogus', 1, 'm', 0)"
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE settings SET daily_budget_micros = -1")

    with pytest.raises(RuntimeError, match="Cannot downgrade 0021"):
        command.downgrade(config, "0020")

    with sqlite3.connect(database_path) as connection:
        connection.execute("DELETE FROM role_bindings WHERE role = 'answering'")
        connection.execute("DELETE FROM role_backups WHERE role = 'answering'")
        connection.execute("DELETE FROM spend_entries WHERE stage = 'answer'")
    command.downgrade(config, "0020")
    with sqlite3.connect(database_path) as connection:
        assert "question_limit_micros" not in {
            column[1] for column in connection.execute("PRAGMA table_info(settings)")
        }
        assert connection.execute("SELECT COUNT(*) FROM spend_entries").fetchone() == (2,)
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO role_bindings (role, connection_id, model, evaluated) VALUES ('answering', 1, 'm', 0)"
            )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE settings SET daily_budget_micros = -1")

    command.upgrade(config, "head")


def test_paper_questions_migration_caps_backfill_at_default_for_large_budgets(tmp_path: Path) -> None:
    app_config = AppConfig(data_dir=tmp_path)
    config = _alembic_config(app_config)
    command.upgrade(config, "0020")
    with sqlite3.connect(tmp_path / DATABASE_FILENAME) as connection:
        connection.execute(
            "INSERT INTO settings (id, daily_budget_micros, top_n, analysis_threshold, embedding_model, "
            "profile_revision, updated_at) VALUES (1, 2000000, 40, 70, 'embed', 0, 'now')"
        )

    command.upgrade(config, "0021")

    with sqlite3.connect(tmp_path / DATABASE_FILENAME) as connection:
        assert connection.execute("SELECT question_limit_micros FROM settings").fetchone() == (200000,)


def test_connection_test_stage_and_review_error_detail_migrations_round_trip_keeping_probe_spend(
    tmp_path: Path,
) -> None:
    """0022 adds the probe stage and model column; downgrading keeps the probes' cost as extract spend."""
    config = _alembic_config(AppConfig(data_dir=tmp_path))
    command.upgrade(config, "head")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        assert "error_detail" in {column[1] for column in connection.execute("PRAGMA table_info(reviews)")}
        assert "test_model" in {column[1] for column in connection.execute("PRAGMA table_info(ai_connections)")}
        connection.execute(
            "INSERT INTO spend_entries (day, stage, model, reserved_micros, actual_micros, status, created_at) "
            "VALUES ('2026-01-01', 'connection_test', 'm', 10, 7, 'settled', 'now')"
        )

    command.downgrade(config, "0021")
    with sqlite3.connect(database_path) as connection:
        assert "error_detail" not in {column[1] for column in connection.execute("PRAGMA table_info(reviews)")}
        assert "test_model" not in {column[1] for column in connection.execute("PRAGMA table_info(ai_connections)")}
        assert connection.execute("SELECT stage, actual_micros FROM spend_entries").fetchall() == [("extract", 7)]
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                "INSERT INTO spend_entries (day, stage, model, reserved_micros, status, created_at) "
                "VALUES ('2026-01-01', 'connection_test', 'm', 1, 'reserved', 'now')"
            )

    command.upgrade(config, "head")


def test_run_transparency_migration_round_trips_a_populated_0023_database(tmp_path: Path) -> None:
    """0024 keeps existing rows while its attribution columns stay null for legacy spend."""
    config = _alembic_config(AppConfig(data_dir=tmp_path))
    command.upgrade(config, "0023")
    database_path = tmp_path / DATABASE_FILENAME
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            INSERT INTO settings (id, daily_budget_micros, top_n, analysis_threshold, embedding_model,
                profile_revision, updated_at) VALUES (1, 100000, 40, 70, 'embed', 0, 'now');
            INSERT INTO papers (arxiv_id, latest_version, title, abstract, authors, categories, created_at, updated_at)
            VALUES ('2601.00001', 1, 'title', 'abstract', '[]', '[]', 'now', 'now');
            INSERT INTO paper_versions (paper_id, version, created_at) VALUES (1, 1, 'now');
            INSERT INTO jobs (type, payload, status, attempts, max_attempts, next_run_at, created_at)
            VALUES ('screen', '{}', 'queued', 0, 1, 'now', 'now');
            INSERT INTO spend_entries (day, stage, job_id, model, reserved_micros, status, created_at)
            VALUES ('2026-01-01', 'extract', 1, 'm', 10, 'reserved', 'now');
            """
        )

    command.upgrade(config, "0024")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT action_id FROM spend_entries").fetchall() == [(None,)]
        assert connection.execute("SELECT action_id FROM jobs").fetchall() == [(None,)]
        assert {"actions", "job_events", "call_papers", "analysis_runs"} <= _table_names(database_path)
        assert "confirm_threshold_micros" in {column[1] for column in connection.execute("PRAGMA table_info(settings)")}

    command.downgrade(config, "0023")
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT id, stage, job_id FROM spend_entries").fetchall() == [(1, "extract", 1)]
        assert connection.execute("SELECT id, type FROM jobs").fetchall() == [(1, "screen")]
        assert not {"actions", "job_events", "call_papers", "analysis_runs"} & _table_names(database_path)
        assert "action_id" not in {column[1] for column in connection.execute("PRAGMA table_info(spend_entries)")}


def test_cost_source_and_unit_count_migration_round_trip(tmp_path: Path) -> None:
    """0025 adds validated cost provenance and action unit counts."""
    config = _alembic_config(AppConfig(data_dir=tmp_path))
    command.upgrade(config, "0024")
    database_path = tmp_path / DATABASE_FILENAME

    command.upgrade(config, "head")
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "INSERT INTO actions (kind, trigger, started_at, unit_count) VALUES ('analyse_now', 'button', 'now', 1)"
        )
        connection.execute(
            "INSERT INTO spend_entries (day, stage, model, reserved_micros, status, created_at, cost_source) "
            "VALUES ('2026-01-01', 'extract', 'm', 10, 'settled', 'now', 'reported')"
        )
        connection.execute(
            "INSERT INTO spend_entries (day, stage, model, reserved_micros, status, created_at, cost_source) "
            "VALUES ('2026-01-01', 'extract', 'm', 10, 'settled', 'now', 'estimate')"
        )
        connection.execute(
            "INSERT INTO spend_entries (day, stage, model, reserved_micros, status, created_at) "
            "VALUES ('2026-01-01', 'extract', 'm', 10, 'reserved', 'now')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE actions SET unit_count = -1")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE spend_entries SET cost_source = 'inferred'")

    command.downgrade(config, "0024")
    with sqlite3.connect(database_path) as connection:
        assert "unit_count" not in {column[1] for column in connection.execute("PRAGMA table_info(actions)")}
        assert "cost_source" not in {column[1] for column in connection.execute("PRAGMA table_info(spend_entries)")}


def test_provider_prices_migration_round_trip(tmp_path: Path) -> None:
    """0026 shares decimal provider price lists across processes."""
    config = _alembic_config(AppConfig(data_dir=tmp_path))
    command.upgrade(config, "0025")
    database_path = tmp_path / DATABASE_FILENAME

    command.upgrade(config, "head")
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "INSERT INTO provider_prices (base_url, prices, fetched_at) "
            "VALUES ('https://provider.test/v1', '{\"model\":[\"0.1\",\"0.2\"]}', '2026-12-17T00:00:00Z')"
        )
        assert connection.execute("SELECT base_url FROM provider_prices").fetchone() == ("https://provider.test/v1",)

    command.downgrade(config, "0025")
    assert "provider_prices" not in _table_names(database_path)
