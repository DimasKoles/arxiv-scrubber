"""Tests for the lazily loaded embedder shared by the worker and the web app."""

from __future__ import annotations

from pathlib import Path

from arxiv_scrubber.adapters.embed import FakeEmbedder, LazyEmbedder


def test_nothing_is_loaded_until_the_embedder_is_used(tmp_path: Path) -> None:
    calls: list[str] = []

    def factory(name: str, cache_dir: Path) -> FakeEmbedder:
        calls.append(name)
        return FakeEmbedder()

    embedder = LazyEmbedder(tmp_path / "models", factory)
    embedder.use_model("configured-embed")

    assert calls == []


def test_loads_the_configured_model_once_on_first_use(tmp_path: Path) -> None:
    calls: list[tuple[str, Path]] = []

    def factory(name: str, cache_dir: Path) -> FakeEmbedder:
        calls.append((name, cache_dir))
        return FakeEmbedder()

    embedder = LazyEmbedder(tmp_path / "models", factory)
    embedder.use_model("configured-embed")

    first = embedder.embed(["a paper"])
    embedder.use_model("other-model")  # ignored once loaded
    second = embedder.embed(["another paper"])

    assert calls == [("configured-embed", tmp_path / "models")]
    assert len(first) == len(second) == 1
    assert embedder.dim == FakeEmbedder().dim
