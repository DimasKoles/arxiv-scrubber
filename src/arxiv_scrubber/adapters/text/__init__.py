"""HTML and PDF text-extraction adapters."""

from .extract import UnreadableDocument, html_to_text, normalise_ws, pdf_to_text

__all__ = ["UnreadableDocument", "html_to_text", "normalise_ws", "pdf_to_text"]
