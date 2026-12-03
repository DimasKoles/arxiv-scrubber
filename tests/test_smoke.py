"""Smoke tests for the application package and its command-line interface."""

from __future__ import annotations

import subprocess
from pathlib import Path
from shutil import which
from stat import S_IMODE

import pytest
from pytest import MonkeyPatch

from arxiv_scrubber import __version__
from arxiv_scrubber.cli import main
from arxiv_scrubber.config import AppConfig, load_config


def test_package_imports() -> None:
    """The package exposes a version after installation."""
    assert __version__


def test_cli_help_lists_all_subcommands() -> None:
    """The installed console script advertises its supported commands."""
    executable = which("arxiv-scrubber")
    assert executable is not None

    result = subprocess.run(  # noqa: S603
        [executable, "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    for command in ("web", "worker", "migrate", "eval"):
        assert command in result.stdout


def test_load_config_reads_data_dir_from_environment(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """The configured data directory comes from the documented environment variable."""
    monkeypatch.setenv("ARXIV_SCRUBBER_DATA_DIR", str(tmp_path))

    config = load_config()

    assert config.data_dir == tmp_path


def test_load_config_persists_a_private_generated_secret(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """An unset secret is generated once with owner-only file permissions."""
    monkeypatch.setenv("ARXIV_SCRUBBER_DATA_DIR", str(tmp_path))

    first_config = load_config()
    second_config = load_config()
    secret_path = tmp_path / "secret_key"

    assert first_config.secret_key
    assert second_config.secret_key == first_config.secret_key
    assert secret_path.read_text(encoding="utf-8") == first_config.secret_key
    assert S_IMODE(secret_path.stat().st_mode) == 0o600


def test_load_config_rejects_an_empty_persisted_secret(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """A corrupted secret file must not silently disable session signing."""
    monkeypatch.setenv("ARXIV_SCRUBBER_DATA_DIR", str(tmp_path))
    (tmp_path / "secret_key").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="secret_key must not be empty"):
        load_config()


def test_evaluation_command_requires_its_sample_and_model_arguments() -> None:
    """Evaluation has an explicit, reproducible input contract."""
    with pytest.raises(SystemExit) as error:
        main(["eval"])

    assert error.value.code == 2


def test_migrate_command_creates_the_configured_data_file(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """The migrate subcommand executes the storage migration entry point."""
    monkeypatch.setenv("ARXIV_SCRUBBER_DATA_DIR", str(tmp_path))

    assert main(["migrate"]) == 0
    assert (tmp_path / "arxiv_scrubber.sqlite3").exists()


def test_migrate_command_reports_missing_sqlite_vec_without_a_traceback(
    monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A missing SQLite extension becomes a useful command-line error."""
    monkeypatch.setattr("arxiv_scrubber.cli.load_config", lambda: AppConfig(data_dir=tmp_path))

    def _fail(_: AppConfig) -> None:
        raise RuntimeError("Unable to load the sqlite-vec extension")

    monkeypatch.setattr("arxiv_scrubber.cli.run_migrations", _fail)

    assert main(["migrate"]) == 1
    assert capsys.readouterr().err == "Unable to load the sqlite-vec extension\n"
