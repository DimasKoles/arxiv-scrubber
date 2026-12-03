"""Tests for the document text-extraction adapter."""

from __future__ import annotations

from io import BytesIO

import pytest
from pypdf import PdfWriter

from arxiv_scrubber.adapters.text import UnreadableDocument, html_to_text, normalise_ws, pdf_to_text


def _text_pdf(text: str) -> bytes:
    """Build a small one-page PDF containing the supplied text."""
    escaped_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 720 Td ({escaped_text}) Tj ET".encode()
    return _pdf_with_content(content)


def _image_only_pdf() -> bytes:
    """Build a one-page PDF with a one-pixel inline image and no text."""
    return _pdf_with_content(b"q 100 0 0 100 72 720 cm BI /W 1 /H 1 /BPC 8 /CS /G /F [/AHx] ID ff> EI Q")


def _pdf_with_content(content: bytes) -> bytes:
    """Build a one-page PDF that contains the supplied page stream."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    document = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, object_data in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{number} 0 obj\n".encode())
        document.extend(object_data)
        document.extend(b"\nendobj\n")
    xref_offset = len(document)
    document.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    document.extend(b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:]))
    document.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode())
    return bytes(document)


def test_normalise_ws_collapses_all_whitespace() -> None:
    assert normalise_ws(" one\n\t two  \u00a0 three ") == "one two three"


def test_pdf_to_text_extracts_a_small_text_pdf() -> None:
    text = "Quantum entanglement is measured with correlated photons. " * 5

    assert pdf_to_text(_text_pdf(text)) == normalise_ws(text)


def test_html_to_text_extracts_an_arxiv_like_page() -> None:
    abstract = "Quantum correlations are measured in a controlled photon experiment. " * 4
    html = f"""
        <html><head><title>Paper</title><script>ignored()</script></head>
        <body><h1>Quantum correlations</h1><p>{abstract}</p></body></html>
    """

    assert html_to_text(html) == normalise_ws(f"Paper Quantum correlations {abstract}")


def test_pdf_to_text_rejects_a_document_with_no_text() -> None:
    with pytest.raises(UnreadableDocument, match="looks like a scanned image"):
        pdf_to_text(_image_only_pdf())


def test_pdf_to_text_rejects_a_renamed_non_pdf() -> None:
    with pytest.raises(UnreadableDocument, match="not a PDF document"):
        pdf_to_text(b"PK\x03\x04a renamed docx file")


def test_pdf_to_text_rejects_an_encrypted_pdf() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("password")
    output = BytesIO()
    writer.write(output)

    with pytest.raises(UnreadableDocument, match="encrypted"):
        pdf_to_text(output.getvalue())
