"""Client for the private cli-runner network API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from arxiv_scrubber.cli_runner.auth import shared_secret


@dataclass(frozen=True)
class RunnerError(Exception):
    code: str
    message: str = ""


@dataclass(frozen=True)
class DeviceCode:
    url: str
    code: str


class CliRunnerClient:
    """Use the runner without exposing its credential volume to the app."""

    def __init__(
        self,
        *,
        base_url: str = "http://cli-runner:8001",
        secret_path: Path = Path("/cli-secret/secret"),
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._secret_path = secret_path
        self._client = client or httpx.Client(timeout=125.0)

    def start_sign_in(self) -> DeviceCode:
        body = self._request("POST", "/signin/start")
        return DeviceCode(url=str(body.get("url", "")), code=str(body.get("code", "")))

    def signed_in(self) -> bool:
        return bool(self._sign_in_status().get("signed_in"))

    def device_code_expired(self) -> bool:
        return bool(self._sign_in_status().get("device_code_expired"))

    def _sign_in_status(self) -> dict[str, Any]:
        return self._request("GET", "/signin/status")

    def run(self, *, model: str, system: str, user: str, schema: dict[str, Any]) -> str:
        body = self._request(
            "POST",
            "/run",
            json={"model": model, "system": system, "user": user, "schema": schema},
        )
        message = body.get("message")
        if not isinstance(message, str):
            raise RunnerError("unavailable")
        return message

    def _request(self, method: str, path: str, *, json: object | None = None) -> dict[str, Any]:
        try:
            response = self._client.request(
                method,
                f"{self._base_url}{path}",
                headers={"X-Cli-Secret": shared_secret(self._secret_path)},
                json=json,
            )
        except (OSError, httpx.HTTPError) as error:
            raise RunnerError("not_running") from error
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", {})
            except ValueError:
                detail = {}
            code = detail.get("code") if isinstance(detail, dict) else None
            message = detail.get("message") if isinstance(detail, dict) else None
            raise RunnerError(
                code if isinstance(code, str) else "unavailable", message if isinstance(message, str) else ""
            )
        try:
            body = response.json()
        except ValueError as error:
            raise RunnerError("unavailable") from error
        if not isinstance(body, dict):
            raise RunnerError("unavailable")
        return body
