"""Deterministic embedding implementation for tests and local development."""

from __future__ import annotations

import hashlib
import math
import re

_WORD_PATTERN = re.compile(r"\w+")


class FakeEmbedder:
    """Hash word tokens into deterministic, L2-normalised vectors."""

    def __init__(self, dim: int = 384) -> None:
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed each text independently without requiring a model download."""
        return [self._embed_text(text) for text in texts]

    def _embed_text(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _WORD_PATTERN.findall(text.lower()):
            value = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
            vector[value % self.dim] += 1.0 if value & 1 else -1.0

        magnitude = math.sqrt(sum(component * component for component in vector))
        if magnitude == 0:
            return vector
        return [component / magnitude for component in vector]
