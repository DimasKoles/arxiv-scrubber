"""The per-install secret shared by the app and isolated CLI runner."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def shared_secret(path: Path) -> str:
    """Return a stable secret, creating it atomically on the shared volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        pass
    value = secrets.token_urlsafe(32)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return path.read_text(encoding="utf-8").strip()
    with os.fdopen(descriptor, "w", encoding="utf-8") as secret_file:
        secret_file.write(value)
    return value
