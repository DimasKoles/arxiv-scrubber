"""Web-server launch safety checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.web.command import run_web


def test_local_development_refuses_a_network_bind(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = AppConfig(data_dir=tmp_path, local_development=True)
    monkeypatch.setattr("arxiv_scrubber.web.command.load_config", lambda: config)

    with pytest.raises(ValueError, match="loopback"):
        run_web(argparse.Namespace(host="0.0.0.0", port=8000))  # noqa: S104 - required unsafe-bind test


def test_local_development_allows_a_loopback_bind(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = AppConfig(data_dir=tmp_path, local_development=True)
    monkeypatch.setattr("arxiv_scrubber.web.command.load_config", lambda: config)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr("arxiv_scrubber.web.command.uvicorn.run", lambda *_, **kwargs: calls.append(kwargs))

    assert run_web(argparse.Namespace(host="127.0.0.1", port=8000)) == 0
    assert calls == [{"factory": True, "host": "127.0.0.1", "port": 8000, "proxy_headers": False, "access_log": False}]


def test_web_command_hides_healthcheck_access_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = AppConfig(data_dir=tmp_path, local_development=True)
    monkeypatch.setattr("arxiv_scrubber.web.command.load_config", lambda: config)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr("arxiv_scrubber.web.command.uvicorn.run", lambda *_, **kwargs: calls.append(kwargs))

    run_web(argparse.Namespace(host="127.0.0.1", port=8000))

    assert calls[0]["access_log"] is False
