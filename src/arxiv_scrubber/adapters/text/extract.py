"""Plain-text extraction for documents supplied to the application."""

from __future__ import annotations

from html.parser import HTMLParser
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

_MINIMUM_TEXT_LENGTH = 200


class UnreadableDocument(ValueError):
    """A document that cannot provide enough text for analysis."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _HTMLTextParser(HTMLParser):
    """Collect ordinary HTML text or LaTeXML document text when available."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._fallback_parts: list[str] = []
        self._document_parts: list[str] = []
        self._ignored_depth = 0
        self._document_depth = 0
        self._has_document = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "article" and "ltx_document" in (attributes.get("class") or "").split():
            self._document_depth += 1
            self._has_document = True
        if tag == "math" and not self._ignored_depth:
            self._append(attributes.get("alttext") or "")
        if tag in {"annotation", "annotation-xml", "footer", "header", "math", "nav", "script", "style"}:
            self._ignored_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "article" and self._document_depth:
            self._document_depth -= 1
        ignored_tags = {"annotation", "annotation-xml", "footer", "header", "math", "nav", "script", "style"}
        if tag in ignored_tags and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth:
            self._append(data)

    def text(self) -> str:
        parts = self._document_parts if self._has_document else self._fallback_parts
        return normalise_ws(" ".join(parts))

    def _append(self, text: str) -> None:
        self._fallback_parts.append(text)
        if self._document_depth:
            self._document_parts.append(text)


def normalise_ws(text: str) -> str:
    """Collapse every run of whitespace to one space."""
    return " ".join(text.split())


def pdf_to_text(data: bytes) -> str:
    """Extract sufficiently substantial text from a PDF upload."""
    if not data.startswith(b"%PDF-"):
        raise UnreadableDocument("The file is not a PDF document.")

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise UnreadableDocument("The PDF document is encrypted and cannot be read.")
        text = normalise_ws(" ".join(page.extract_text() or "" for page in reader.pages))
    except UnreadableDocument:
        raise
    except (PdfReadError, OSError, ValueError) as error:
        raise UnreadableDocument("The PDF document could not be read.") from error

    _require_substantial_text(text, "The file has no extractable text (it looks like a scanned image).")
    return text


def html_to_text(html: str) -> str:
    """Extract sufficiently substantial visible text from HTML."""
    text = visible_html_text(html)
    _require_substantial_text(text, "The HTML document has no extractable text.")
    return text


def visible_html_text(html: str) -> str:
    """Extract visible text, preferring a LaTeXML document subtree when present."""
    parser = _HTMLTextParser()
    parser.feed(html)
    parser.close()
    return parser.text()


def _require_substantial_text(text: str, reason: str) -> None:
    if len("".join(text.split())) < _MINIMUM_TEXT_LENGTH:
        raise UnreadableDocument(reason)
