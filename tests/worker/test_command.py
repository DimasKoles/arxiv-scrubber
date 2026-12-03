"""Tests for the worker command startup path."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pytest import MonkeyPatch

from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.worker import command


def test_worker_logs_before_waiting_for_web_migrations(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    """A worker started before web explains why it has not yet claimed work."""
    logger = logging.getLogger("test-worker")
    messages: list[str] = []
    monkeypatch.setattr(command, "load_config", lambda: AppConfig(data_dir=tmp_path))
    monkeypatch.setattr(command, "configure", lambda _: logger)
    monkeypatch.setattr(command, "wait_for_migrations", lambda _: messages.append("waited"))
    monkeypatch.setattr(command, "run", lambda _: messages.append("ran"))
    monkeypatch.setattr(logger, "info", messages.append)

    assert command.run_worker(argparse.Namespace()) == 0
    assert messages == ["waiting for database migrations", "waited", "ran"]
