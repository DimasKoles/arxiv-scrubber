"""Embedder that loads the local model on first use, shared by the worker and the web app."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Any

from .sentence import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder

EmbedderFactory = Callable[[str, Path], Any]


class LazyEmbedder:
    """Load the local embedding model on first use, once per process; loading takes seconds."""

    def __init__(self, cache_dir: Path, factory: EmbedderFactory | None = None) -> None:
        self._cache_dir = cache_dir
        self._factory = factory or (lambda name, cache: SentenceTransformerEmbedder(name, cache_dir=cache))
        self._model_name = DEFAULT_MODEL_NAME
        self._embedder: Any = None
        self._lock = Lock()

    def use_model(self, model_name: str | None) -> None:
        """Remember the configured model name; takes effect at the first load."""
        with self._lock:
            if model_name and self._embedder is None:
                self._model_name = model_name

    def _loaded(self) -> Any:
        with self._lock:
            if self._embedder is None:
                self._embedder = self._factory(self._model_name, self._cache_dir)
        return self._embedder

    @property
    def dim(self) -> int:
        return int(self._loaded().dim)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return list(self._loaded().embed(texts))
