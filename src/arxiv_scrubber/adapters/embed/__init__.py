"""Local embedding-model adapter."""

from .base import Embedder
from .fake import FakeEmbedder
from .lazy import EmbedderFactory, LazyEmbedder
from .sentence import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder

__all__ = [
    "DEFAULT_MODEL_NAME",
    "Embedder",
    "EmbedderFactory",
    "FakeEmbedder",
    "LazyEmbedder",
    "SentenceTransformerEmbedder",
]
