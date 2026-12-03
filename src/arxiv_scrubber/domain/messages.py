"""Locale-independent messages returned by domain and service code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Message:
    """A user-visible message code and its interpolation values."""

    code: str
    params: Mapping[str, str | int] = field(default_factory=dict)
