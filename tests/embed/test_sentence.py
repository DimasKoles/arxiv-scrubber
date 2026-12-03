"""Tests for the optional sentence-transformers adapter."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest

from arxiv_scrubber.adapters.embed import SentenceTransformerEmbedder, sentence

pytestmark = pytest.mark.skipif(
    find_spec("sentence_transformers") is None,
    reason="embed dependency group is not installed",
)


class _Vectors(list[list[float]]):
    def tolist(self) -> list[list[float]]:
        return self


class _Model:
    def __init__(self, _: str, *, cache_folder: str) -> None:
        self.cache_folder = cache_folder

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, _: list[str], *, normalize_embeddings: bool, show_progress_bar: bool) -> _Vectors:
        assert normalize_embeddings
        assert not show_progress_bar
        return _Vectors([[1.0] + [0.0] * 383])


def test_sentence_transformer_embedder_returns_normalised_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sentence, "import_module", lambda _: SimpleNamespace(SentenceTransformer=_Model))
    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", cache_dir=tmp_path)

    vectors = embedder.embed(["quantum photon entanglement"])

    assert vectors == [[1.0] + [0.0] * 383]
    assert len(vectors[0]) == embedder.dim == 384
