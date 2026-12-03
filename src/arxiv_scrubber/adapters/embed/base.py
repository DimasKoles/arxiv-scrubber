"""Shared interface for local text embedders."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    """Create L2-normalised vectors for a batch of texts."""

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector for every supplied text."""
