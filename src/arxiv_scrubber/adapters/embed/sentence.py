"""Optional sentence-transformers implementation of the embedding interface."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any, cast

from arxiv_scrubber.config import AppConfig

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"


class SentenceTransformerEmbedder:
    """Embed text with the configured local sentence-transformers model."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, *, cache_dir: Path | None = None) -> None:
        try:
            sentence_transformers = cast(Any, import_module("sentence_transformers"))
        except ImportError as error:
            message = "Install the 'embed' dependency group to use the sentence-transformer embedder."
            raise RuntimeError(message) from error

        model_cache_dir = cache_dir or AppConfig().data_dir / "models"
        self._model = sentence_transformers.SentenceTransformer(model_name, cache_folder=str(model_cache_dir))
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            raise ValueError("The sentence-transformers model does not report an embedding dimension.")
        self.dim = int(dimension)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return L2-normalised vectors for the supplied texts."""
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return cast(list[list[float]], vectors.tolist())
