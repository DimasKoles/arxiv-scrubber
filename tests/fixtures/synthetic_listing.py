"""Synthetic arXiv listings used by end-to-end pipeline tests."""

from __future__ import annotations

from datetime import date

from arxiv_scrubber.adapters.arxiv import Listing, ListingItem


def announcement_listing(*, count: int, announce_date: date, category: str) -> Listing:
    """Build a deterministic announcement without a network fixture of the same size."""
    return Listing(
        announce_date=announce_date,
        items=[
            ListingItem(
                arxiv_id=f"2601.{number:05d}",
                version=1,
                kind="new",
                title=f"Quantum ranking study {number}",
                abstract=f"Quantum ranking analysis for synthetic paper {number}.",
                authors=["Test Researcher"],
                categories=[category],
            )
            for number in range(count)
        ],
    )
