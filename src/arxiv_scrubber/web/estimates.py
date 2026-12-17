"""Estimate fragment shown next to every button that may spend money (SCR-04, SCR-07)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Draft, Paper, Researcher
from arxiv_scrubber.domain import review as review_rules
from arxiv_scrubber.domain import search as search_rules
from arxiv_scrubber.domain.errors import DomainError
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.services.estimates import Estimate, estimate, recent_announcement_papers
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.templating import render, translator

router = APIRouter()

MAX_IDENTIFIERS = 1000
# An initial review screens every paper of the period and reads about one in twenty.
_ANALYSED_SHARE = 0.05
_ANNOUNCEMENT_WEEKDAYS = frozenset(range(5))


class _BadInput(Exception):
    def __init__(self, message: Message | None = None) -> None:
        super().__init__("bad estimate input")
        self.message = message or Message("estimate.input_invalid")


@router.get("/estimates/{kind}")
def estimate_fragment(
    request: Request,
    kind: str,
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[Researcher, Depends(require_researcher)],
) -> Response:
    """Estimate one action before its button is pressed; writes nothing and calls no provider."""
    build = _BUILDERS.get(kind)
    if build is None:
        raise HTTPException(status_code=404)
    try:
        found = build(session, request.query_params, datetime.now(UTC))
    except _BadInput as error:
        text = render_message(error.message, translator(request))
        return render(request, "estimates/error.html", status_code=422, message=text)
    return render(request, "estimates/fragment.html", estimate=found)


def next_run_estimate(session: Session, now: datetime | None = None) -> Estimate:
    """What the next scheduled run is expected to do, from the recent announcements."""
    return estimate(session, "digest_run", now=now or datetime.now(UTC))


def _integer(query: Mapping[str, str], name: str, *, upper: int | None = None) -> int:
    value = query.get(name)
    try:
        number = int(value or "")
    except (TypeError, ValueError):
        raise _BadInput from None
    if number < 1 or (upper is not None and number > upper):
        raise _BadInput
    return number


def _date(query: Mapping[str, str], name: str) -> date:
    try:
        return date.fromisoformat(getattr(query, "get")(name) or "")  # noqa: B009
    except ValueError:
        raise _BadInput from None


def _period_papers(session: Session, start: date, end: date) -> int:
    """Papers expected in a period: the recent daily mean for every announcement weekday of it."""
    days = sum(
        1
        for offset in range((end - start).days + 1)
        if (start + timedelta(days=offset)).weekday() in _ANNOUNCEMENT_WEEKDAYS
    )
    return days * recent_announcement_papers(session)


def _analyse_now(session: Session, query: Mapping[str, str], now: datetime) -> Estimate:
    paper_id = _integer(query, "paper_id")
    if session.scalar(select(Paper.id).where(Paper.id == paper_id)) is None:
        raise _BadInput
    return estimate(session, "analyse_now", now=now)


def _import(session: Session, query: Mapping[str, str], now: datetime) -> Estimate:
    return estimate(session, "import", now=now, units=_integer(query, "count", upper=MAX_IDENTIFIERS))


def _draft_extraction(session: Session, query: Mapping[str, str], now: datetime) -> Estimate:
    draft_id = _integer(query, "draft_id")
    if session.scalar(select(Draft.id).where(Draft.id == draft_id)) is None:
        raise _BadInput
    return estimate(session, "draft_extraction", now=now)


def _run_now(session: Session, query: Mapping[str, str], now: datetime) -> Estimate:
    return estimate(session, "run_now", now=now)


def _paper_question(session: Session, query: Mapping[str, str], now: datetime) -> Estimate:
    return estimate(session, "paper_question", now=now)


def _period(query: Mapping[str, str]) -> tuple[date, date]:
    return _date(query, "from"), _date(query, "to")


def _period_search(session: Session, query: Mapping[str, str], now: datetime) -> Estimate:
    start, end = _period(query)
    try:
        search_rules.validate_period(start, end)
    except DomainError as error:
        raise _BadInput(error.message) from None
    return estimate(session, "period_search", now=now, units=_period_papers(session, start, end))


def _initial_review(session: Session, query: Mapping[str, str], now: datetime) -> Estimate:
    start, end = _period(query)
    try:
        review_rules.validate_period(start, end, now.date())
    except DomainError as error:
        raise _BadInput(error.message) from None
    papers = _period_papers(session, start, end)
    return estimate(
        session, "initial_review", now=now, units=papers, judged=papers, analyses=math.ceil(_ANALYSED_SHARE * papers)
    )


_BUILDERS: dict[str, Callable[[Session, Mapping[str, str], datetime], Estimate]] = {
    "analyse_now": _analyse_now,
    "import": _import,
    "draft_extraction": _draft_extraction,
    "run_now": _run_now,
    "paper_question": _paper_question,
    "period_search": _period_search,
    "initial_review": _initial_review,
}
