"""Tests for the worker command startup path."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from pytest import MonkeyPatch

from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.logging import _JsonFormatter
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


def test_paused_job_log_includes_only_the_reason_code_and_resume_time() -> None:
    record = logging.makeLogRecord(
        {"msg": "job paused", "args": (), "job": 9, "reason": "limit_reached", "resume_at": "2026-01-03T05:30:00Z"}
    )

    entry = json.loads(_JsonFormatter("worker").format(record))

    assert entry["reason"] == "limit_reached"
    assert entry["resume_at"] == "2026-01-03T05:30:00Z"
