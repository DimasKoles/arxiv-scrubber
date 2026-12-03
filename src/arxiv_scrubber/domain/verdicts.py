"""Evidence requirements for claim verdicts."""

from __future__ import annotations

from enum import StrEnum

from arxiv_scrubber.domain.quotes import quote_found


class Verdict(StrEnum):
    """The possible relationships between a paper and a research claim."""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    EXTENDS = "extends"
    UNRELATED = "unrelated"
    UNCLEAR = "unclear"


def enforce_evidence(
    verdict: Verdict, quote: str | None, paper_text: str, abstract: str | None = None
) -> tuple[Verdict, str | None]:
    """Downgrade unsupported consequential verdicts and omit weak optional quotes.

    A quote counts as found when it occurs in the paper text or in the abstract.
    """
    if quote_found(quote, paper_text) or (abstract is not None and quote_found(quote, abstract)):
        return verdict, quote
    if verdict in {Verdict.SUPPORTS, Verdict.CONTRADICTS, Verdict.EXTENDS}:
        return Verdict.UNCLEAR, None
    return verdict, None
