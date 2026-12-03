"""The runner accepts commands only from a holder of the shared-volume secret."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from arxiv_scrubber.cli_runner.auth import shared_secret
from arxiv_scrubber.cli_runner.service import _CommandFailed, _DeviceSignIn, create_app


def test_runner_rejects_a_missing_or_wrong_secret(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "secret"))

    assert client.get("/signin/status").status_code == 401
    assert client.get("/signin/status", headers={"X-Cli-Secret": "wrong"}).status_code == 401


def test_runner_accepts_the_shared_secret_and_reports_sign_in_status(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    secret_path = tmp_path / "secret"

    async def logged_in(*args: object, **kwargs: object) -> str:
        return "Logged in with ChatGPT"

    monkeypatch.setattr("arxiv_scrubber.cli_runner.service._command", logged_in)
    client = TestClient(create_app(secret_path))

    response = client.get("/signin/status", headers={"X-Cli-Secret": shared_secret(secret_path)})

    assert response.json() == {"signed_in": True, "device_code_expired": False}


def test_runner_reports_a_nonzero_not_logged_in_status_as_signed_out(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    secret_path = tmp_path / "secret"

    async def signed_out(*args: object, **kwargs: object) -> str:
        raise _CommandFailed("Not logged in")

    monkeypatch.setattr("arxiv_scrubber.cli_runner.service._command", signed_out)
    client = TestClient(create_app(secret_path))

    response = client.get("/signin/status", headers={"X-Cli-Secret": shared_secret(secret_path)})

    assert response.json() == {"signed_in": False, "device_code_expired": False}


class _ExpiredDeviceFlow:
    async def start(self) -> str:
        return "Open https://auth.openai.example/device and enter ABCD-EFGH"

    async def expired(self) -> bool:
        return True

    async def finish(self) -> None:
        return None


def test_runner_reports_when_the_current_device_code_has_expired(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    secret_path = tmp_path / "secret"

    async def signed_out(*args: object, **kwargs: object) -> str:
        raise _CommandFailed("Not logged in")

    monkeypatch.setattr("arxiv_scrubber.cli_runner.service._command", signed_out)
    client = TestClient(create_app(secret_path, device_flow=_ExpiredDeviceFlow()))

    response = client.get("/signin/status", headers={"X-Cli-Secret": shared_secret(secret_path)})

    assert response.json() == {"signed_in": False, "device_code_expired": True}


class _Process:
    def __init__(self) -> None:
        self.stdout = self
        self.returncode: int | None = None
        self.killed = False
        self.waited = False

    async def read(self, _: int) -> bytes:
        return b"Open https://auth.openai.example/device and enter ABCD-EFGH"

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        self.waited = True
        return self.returncode or 0


def test_starting_a_new_device_flow_reaps_the_previous_child(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    first, second = _Process(), _Process()
    processes = iter((first, second))

    async def start_process(*args: object, **kwargs: object) -> _Process:
        return next(processes)

    monkeypatch.setattr("arxiv_scrubber.cli_runner.service.asyncio.create_subprocess_exec", start_process)

    async def exercise() -> None:
        flow = _DeviceSignIn()
        await flow.start()
        await flow.start()
        await flow.finish()

    asyncio.run(exercise())

    assert first.killed and first.waited
    assert second.killed and second.waited


def test_runner_rejects_a_token_shaped_cli_reply(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    secret_path = tmp_path / "secret"
    token = "sk-secret-token-value-that-must-not-pass"  # noqa: S105 - untrusted CLI reply fixture

    async def reply(command: list[str], **kwargs: object) -> str:
        Path(command[command.index("-o") + 1]).write_text(token, encoding="utf-8")
        return ""

    monkeypatch.setattr("arxiv_scrubber.cli_runner.service._command", reply)
    client = TestClient(create_app(secret_path))

    response = client.post(
        "/run",
        headers={"X-Cli-Secret": shared_secret(secret_path)},
        json={"model": "gpt-5.6-terra", "system": "system", "user": "user", "schema": {"type": "object"}},
    )

    assert response.status_code == 502
    assert token not in response.text


def test_runner_exec_disables_file_reading_tools_and_inherited_shell_environment(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    secret_path = tmp_path / "secret"
    command_seen: list[str] = []

    async def reply(command: list[str], **kwargs: object) -> str:
        command_seen.extend(command)
        Path(command[command.index("-o") + 1]).write_text('{"ok": true}', encoding="utf-8")
        return ""

    monkeypatch.setattr("arxiv_scrubber.cli_runner.service._command", reply)
    client = TestClient(create_app(secret_path))

    response = client.post(
        "/run",
        headers={"X-Cli-Secret": shared_secret(secret_path)},
        json={"model": "gpt-5.6-terra", "system": "system", "user": "user", "schema": {"type": "object"}},
    )

    assert response.status_code == 200
    assert command_seen[command_seen.index("-c") + 1] == "shell_environment_policy.inherit=none"
    assert "features.shell_tool=false" in command_seen
    assert "features.view_image=false" in command_seen
