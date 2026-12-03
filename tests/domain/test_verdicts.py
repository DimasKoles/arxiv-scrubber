from __future__ import annotations

import pytest

from arxiv_scrubber.domain.verdicts import Verdict, enforce_evidence

_PAPER_TEXT = "The experiment shows a detailed passage with enough evidence for the stated claim."
_QUOTE = "detailed passage with enough evidence for the stated claim"


@pytest.mark.parametrize("verdict", [Verdict.SUPPORTS, Verdict.CONTRADICTS, Verdict.EXTENDS])
@pytest.mark.parametrize("quote", [None, "short", "a sufficiently long quote that is not in the paper text"])
def test_consequential_verdicts_without_evidence_become_unclear(verdict: Verdict, quote: str | None) -> None:
    assert enforce_evidence(verdict, quote, _PAPER_TEXT) == (Verdict.UNCLEAR, None)


@pytest.mark.parametrize("verdict", list(Verdict))
def test_a_found_quote_keeps_every_verdict(verdict: Verdict) -> None:
    assert enforce_evidence(verdict, _QUOTE, _PAPER_TEXT) == (verdict, _QUOTE)


@pytest.mark.parametrize("verdict", [Verdict.UNRELATED, Verdict.UNCLEAR])
def test_optional_verdicts_discard_unfound_quotes(verdict: Verdict) -> None:
    assert enforce_evidence(verdict, "not a paper quotation of sufficient length", _PAPER_TEXT) == (verdict, None)


def test_a_quote_found_only_in_the_abstract_counts() -> None:
    abstract = "We report a detailed abstract sentence that carries the stated result."
    quote = "a detailed abstract sentence that carries the stated result"
    assert enforce_evidence(Verdict.SUPPORTS, quote, _PAPER_TEXT, abstract) == (Verdict.SUPPORTS, quote)
    assert enforce_evidence(Verdict.SUPPORTS, quote, _PAPER_TEXT) == (Verdict.UNCLEAR, None)
    assert enforce_evidence(Verdict.SUPPORTS, "found in neither of the two texts", _PAPER_TEXT, abstract) == (
        Verdict.UNCLEAR,
        None,
    )
