"""Structured application logging."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any


class _JsonFormatter(logging.Formatter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self._service = service

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "service": self._service,
            "msg": record.getMessage(),
        }
        for field in ("job", "paper", "announcement", "paper_count", "error_class", "reason", "resume_at"):
            value = getattr(record, field, None)
            if value is not None:
                entry[field] = value
        return json.dumps(entry, separators=(",", ":"))


def configure(service: str) -> logging.Logger:
    """Configure and return the application logger for one process role."""
    logger = logging.getLogger("arxiv_scrubber")
    logger.handlers.clear()
    output = logging.StreamHandler(sys.stdout)
    output.setFormatter(_JsonFormatter(service))
    logger.addHandler(output)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
