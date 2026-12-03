from __future__ import annotations

import pytest

from arxiv_scrubber.domain.arxiv_ids import ArxivId, parse_arxiv_id, split_ids
from arxiv_scrubber.domain.errors import InvalidArxivId


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2611.01234v2", ArxivId("2611.01234", 2)),
        ("arXiv:2611.01234", ArxivId("2611.01234", None)),
        ("https://arxiv.org/abs/2611.01234v3", ArxivId("2611.01234", 3)),
        ("hep-th/9901001v4", ArxivId("hep-th/9901001", 4)),
        ("  2611.1234  ", ArxivId("2611.1234", None)),
    ],
)
def test_parse_arxiv_id_accepts_supported_forms(text: str, expected: ArxivId) -> None:
    assert parse_arxiv_id(text) == expected


@pytest.mark.parametrize("text", ["hello", "2611.123", "https://arxiv.org/pdf/2611.01234", "cs/123456"])
def test_parse_arxiv_id_rejects_invalid_forms(text: str) -> None:
    with pytest.raises(InvalidArxivId):
        parse_arxiv_id(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2611.01234, hep-th/9901001 2611.01234", ["2611.01234", "hep-th/9901001"]),
        ("", []),
        ("a\n\tb,,,c", ["a", "b", "c"]),
    ],
)
def test_split_ids_preserves_first_occurrences(text: str, expected: list[str]) -> None:
    assert split_ids(text) == expected
