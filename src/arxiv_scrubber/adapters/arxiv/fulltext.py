"""Text extraction helpers for arXiv HTML and PDF full texts."""

from arxiv_scrubber.adapters.text.extract import visible_html_text


def html_to_text(content: str) -> str:
    """Return readable text from arXiv's HTML rendering."""
    return visible_html_text(content)
