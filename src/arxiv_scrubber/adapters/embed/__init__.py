"""Local embedding-model adapter."""

from .base import Embedder
from .fake import FakeEmbedder
from .sentence import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder

__all__ = ["DEFAULT_MODEL_NAME", "Embedder", "FakeEmbedder", "SentenceTransformerEmbedder"]
