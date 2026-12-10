"""Revised-paper marks for digest, search, and review cards."""

from __future__ import annotations

import re
from collections.abc import Collection
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import AnnouncementPaper

_ID_MONTH = re.compile(r"^(?:[a-z\-]+(?:\.[A-Z]{2})?/)?(\d{2})(\d{2})(?:\d+|\.\d+)")


def original_month(arxiv_id: str) -> date | None:
    """First day of the month an arXiv id was assigned in, which is the month of the first submission."""
    match = _ID_MONTH.match(arxiv_id)
    if match is None:
        return None
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        return None
    return date(2000 + year if year < 91 else 1900 + year, month, 1)


def replaced_paper_ids(session: Session, paper_ids: Collection[int]) -> set[int]:
    """Papers that were only ever announced as a replacement, never as a new or cross-listed paper."""
    links = session.execute(
        select(AnnouncementPaper.paper_id, AnnouncementPaper.kind).where(AnnouncementPaper.paper_id.in_(paper_ids))
    ).all()
    kinds: dict[int, set[str]] = {}
    for paper_id, kind in links:
        kinds.setdefault(paper_id, set()).add(kind)
    return {paper_id for paper_id, found in kinds.items() if "replaced" in found and not found & {"new", "cross"}}
