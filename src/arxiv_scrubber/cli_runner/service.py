"""Private runner that gives the Codex CLI an empty, read-only workspace."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from arxiv_scrubber.cli_runner.auth import shared_secret

_MAX_REPLY_BYTES = 64 * 1024
_DEVICE_FLOW_SECONDS = 10 * 60
_URL = re.compile(r"https://\S+")
_CODE = re.compile(r"\b[A-Z0-9]{4}(?:-[A-Z0-9]{4})+\b")
_TOKEN = re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|(?:Bearer|eyJ)[A-Za-z0-9._-]{16,})")


class RunRequest(BaseModel):
    model: str
    system: str
    user: str
    schema_: dict[str, Any] = Field(alias="schema")

    model_config = {"populate_by_name": True}


def create_app(secret_path: Path = Path("/cli-secret/secret"), *, device_flow: _DeviceSignIn | None = None) -> FastAPI:
    app = FastAPI()
    secret = shared_secret(secret_path)
    flow = device_flow or _DeviceSignIn()

    def authorised(value: str | None) -> None:
        if value != secret:
            raise HTTPException(401, detail={"code": "unauthorised"})

    @app.post("/signin/start")
    async def start_sign_in(x_cli_secret: str | None = Header(default=None)) -> dict[str, str]:
        authorised(x_cli_secret)
        output = await flow.start()
        url = _URL.search(output)
        code = _CODE.search(output)
        if url is None or code is None:
            raise HTTPException(503, detail={"code": "unavailable"})
        return {"url": url.group(0), "code": code.group(0)}

    @app.get("/signin/status")
    async def sign_in_status(x_cli_secret: str | None = Header(default=None)) -> dict[str, bool]:
        authorised(x_cli_secret)
        expired = await flow.expired()
        try:
            output = await _command(["codex", "login", "status"], timeout=10, failure_output="combined")
        except _CommandFailed as error:
            if _is_signed_out(error.output):
                return {"signed_in": False, "device_code_expired": expired}
            raise HTTPException(503, detail={"code": "unavailable"}) from error
        signed_in = "logged_in" in output.lower().replace(" ", "_") and not _is_signed_out(output)
        if signed_in:
            await flow.finish()
        return {"signed_in": signed_in, "device_code_expired": expired and not signed_in}

    @app.post("/run")
    async def run(request: RunRequest, x_cli_secret: str | None = Header(default=None)) -> dict[str, str]:
        authorised(x_cli_secret)
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            schema_path = workdir / "schema.json"
            reply_path = workdir / "reply.txt"
            schema_path.write_text(json.dumps(request.schema_), encoding="utf-8")
            prompt = f"{request.system}\n\n{request.user}"
            try:
                await _command(
                    [
                        "codex",
                        "exec",
                        "--ephemeral",
                        "--skip-git-repo-check",
                        "-c",
                        "shell_environment_policy.inherit=none",
                        "-c",
                        "features.shell_tool=false",
                        "-c",
                        "features.view_image=false",
                        "-s",
                        "read-only",
                        "-m",
                        request.model,
                        "--output-schema",
                        str(schema_path),
                        "-o",
                        str(reply_path),
                        "-C",
                        str(workdir),
                        "-",
                    ],
                    timeout=120,
                    input_text=prompt,
                )
            except _CommandFailed as error:
                code = _error_code(error.output)
                detail: dict[str, str] = {"code": code}
                if code == "model_unavailable":
                    detail["message"] = _safe_message(error.output)
                raise HTTPException(502, detail=detail) from error
            try:
                message = reply_path.read_text(encoding="utf-8")
            except OSError as error:
                raise HTTPException(502, detail={"code": "unavailable"}) from error
        if len(message.encode()) > _MAX_REPLY_BYTES or _TOKEN.search(message):
            raise HTTPException(502, detail={"code": "unavailable"})
        return {"message": message}

    return app


class _CommandFailed(RuntimeError):
    def __init__(self, output: str) -> None:
        self.output = output


async def _command(
    command: Sequence[str], *, timeout: int, input_text: str | None = None, failure_output: str = "stderr"
) -> str:
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        payload = None if input_text is None else input_text.encode()
        output, error_output = await asyncio.wait_for(process.communicate(payload), timeout)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise _CommandFailed("") from None
    text = output.decode(errors="replace")[-_MAX_REPLY_BYTES:]
    if process.returncode not in {0, None}:
        failure = error_output.decode(errors="replace")[-_MAX_REPLY_BYTES:]
        if failure_output == "combined":
            failure = f"{text}\n{failure}"[-_MAX_REPLY_BYTES:]
        raise _CommandFailed(failure)
    return text


class _DeviceSignIn:
    """Own one device-login child at a time, with a bounded lifetime."""

    def __init__(self) -> None:
        self._process: asyncio.subprocess.Process | None = None
        self._expires_at = 0.0
        self._did_expire = False

    async def start(self) -> str:
        await self.finish()
        self._did_expire = False
        process = await asyncio.create_subprocess_exec(
            "codex", "login", "--device-auth", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
        self._process = process
        self._expires_at = asyncio.get_running_loop().time() + _DEVICE_FLOW_SECONDS
        if process.stdout is None:
            await self.finish()
            raise HTTPException(503, detail={"code": "unavailable"})
        try:
            output = await asyncio.wait_for(process.stdout.read(4096), 10)
        except TimeoutError:
            await self.finish()
            raise HTTPException(503, detail={"code": "unavailable"}) from None
        return output.decode(errors="replace")

    async def expired(self) -> bool:
        process = self._process
        if process is None:
            return self._did_expire
        if process.returncode is not None or asyncio.get_running_loop().time() >= self._expires_at:
            self._did_expire = True
            await self.finish()
        return self._did_expire

    async def finish(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.returncode is None:
            process.kill()
        await process.wait()


def _error_code(output: str) -> str:
    lowered = output.lower()
    if "sign in" in lowered or "logged out" in lowered:
        return "signed_out"
    if "limit" in lowered or "rate limit" in lowered or "quota" in lowered:
        return "limit"
    if "model" in lowered and ("not available" in lowered or "not supported" in lowered):
        return "model_unavailable"
    return "unavailable"


def _is_signed_out(output: str) -> bool:
    lowered = output.lower()
    return "not logged in" in lowered or "not signed in" in lowered or "logged out" in lowered


def _safe_message(output: str) -> str:
    """Keep the plan/model explanation, never a token-shaped value, and bound its stored/displayed size."""
    return _TOKEN.sub("[redacted]", output.strip())[-1024:]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")  # noqa: S104 - the compose network is the service boundary
    parser.add_argument("--port", type=int, default=8001)
    arguments = parser.parse_args(argv)
    uvicorn.run(create_app(), host=arguments.host, port=arguments.port)
    return 0
