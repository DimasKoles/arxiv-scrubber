from __future__ import annotations

import pytest

from arxiv_scrubber.domain.quotes import normalise, quote_found


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  The ‘ﬁeld’—is\n  useful. ", "the 'field'-is useful."),
        ("A hyphen-\nated word", "a hyphenated word"),
    ],
)
def test_normalise_unifies_typography_and_whitespace(text: str, expected: str) -> None:
    assert normalise(text) == expected


@pytest.mark.parametrize(
    ("quote", "paper_text", "expected"),
    [
        ("This ‘quoted’ passage has enough words.", "Here is this 'quoted' passage has enough words. End.", True),
        ("A hyphen-\nated quotation has enough text.", "A hyphenated quotation has enough text.", True),
        ("Too short", "Too short but present", False),
        (None, "Any paper text", False),
        ("A long quote that is absent from this paper.", "Different paper contents entirely.", False),
    ],
)
def test_quote_found_requires_a_substantial_normalised_substring(
    quote: str | None, paper_text: str, expected: bool
) -> None:
    assert quote_found(quote, paper_text) is expected
