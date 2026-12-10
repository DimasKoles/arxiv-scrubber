"""Filter value object and counter keys of the overview card and the analytics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.profile import is_category_code

PERIOD_ORDER_ERROR = "overview.period_order"
PERIOD_FUTURE_ERROR = "overview.period_future"


class Counter(StrEnum):
    """Keys of the counters; the list behind a counter is addressed by the same key."""

    OWN_PAPERS = "own_papers"
    RELATED_ALL = "related_all"
    RELATED_MONTH = "related_month"
    RELATED_OTHERWISE_ALL = "related_otherwise_all"
    RELATED_OTHERWISE_MONTH = "related_otherwise_month"
    SCREENED = "screened"
    DEEPLY_ANALYSED = "deeply_analysed"
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    EXTENDS = "extends"
    UNCLEAR = "unclear"
    DISPUTED = "disputed"
    OUT_OF_DATE = "out_of_date"
    EARLIER_WORDING = "earlier_wording"


@dataclass(frozen=True)
class OverviewFilter:
    """Period, category and claim an analytics view is limited to; ``None`` means no limit."""

    period_start: date | None = None
    period_end: date | None = None
    category: str | None = None
    claim_id: int | None = None

    @classmethod
    def parse(cls, raw: Mapping[str, str | None], today: date) -> OverviewFilter | Message:
        """Build a filter from form values, or return the message code of the rule it breaks.

        Empty or malformed fields mean "no limit". A period ending after ``today`` is rejected,
        so a period ending today is valid.
        """
        start = _parse_date(raw.get("period_start"))
        end = _parse_date(raw.get("period_end"))
        if start is not None and end is not None and start > end:
            return Message(PERIOD_ORDER_ERROR)
        if (start is not None and start > today) or (end is not None and end > today):
            return Message(PERIOD_FUTURE_ERROR)
        return cls(start, end, _parse_category(raw.get("category")), _parse_claim_id(raw.get("claim_id")))


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value.strip()) if value and value.strip() else None
    except ValueError:
        return None


def _parse_category(value: str | None) -> str | None:
    code = (value or "").strip()
    return code if is_category_code(code) else None


def _parse_claim_id(value: str | None) -> int | None:
    text = (value or "").strip()
    return int(text) if text.isascii() and text.isdecimal() and int(text) > 0 else None
