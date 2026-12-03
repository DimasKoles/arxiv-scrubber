"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODEL_SCREEN = "openai/gpt-6.1-terra"
DEFAULT_MODEL_ANALYSE = "openai/gpt-6.1-terra"
DEFAULT_MODEL_EXTRACT = "anthropic/claude-haiku-5.5"


class AppConfig(BaseSettings):
    """Runtime settings for the arxiv-scrubber application."""

    model_config = SettingsConfigDict(env_prefix="ARXIV_SCRUBBER_")

    data_dir: Path = Path("/data")
    secret_key: str | None = Field(default=None, repr=False)
    contact_email: str | None = None
    log_level: str = "INFO"
    session_https_only: bool = False
    local_development: bool = False


def load_config() -> AppConfig:
    """Load settings and create a persistent secret when none is configured."""
    config = AppConfig()
    if config.secret_key is None:
        config.secret_key = _load_or_create_secret(config.data_dir)
    elif not config.secret_key:
        raise ValueError("secret_key must not be empty")
    return config


def _load_or_create_secret(data_dir: Path) -> str:
    """Return the single application secret stored in the configured data directory."""
    data_dir.mkdir(parents=True, exist_ok=True)
    secret_path = data_dir / "secret_key"
    try:
        return _read_secret(secret_path)
    except FileNotFoundError:
        pass

    secret = secrets.token_urlsafe(32)
    temporary_path = data_dir / f".secret_key.{secrets.token_hex(16)}"
    descriptor = os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as secret_file:
            secret_file.write(secret)
        try:
            os.link(temporary_path, secret_path)
        except FileExistsError:
            return _read_secret(secret_path)
        return secret
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_secret(secret_path: Path) -> str:
    """Read a non-empty secret from its persistent file."""
    secret = secret_path.read_text(encoding="utf-8").strip()
    if not secret:
        raise ValueError("secret_key must not be empty")
    return secret
