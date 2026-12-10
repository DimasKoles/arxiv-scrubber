"""Overview card, the lists behind its counters, and the analytics pages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Annotated, Any
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.domain.budget import micros_to_usd
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.overview import Counter, OverviewFilter
from arxiv_scrubber.i18n import researcher_today
from arxiv_scrubber.services.overview import (
    ClaimPoint,
    ClaimTrend,
    OnboardingState,
    claim_series,
    counters,
    field_series,
    filter_options,
    materialised,
    method_groups,
    overview_card,
    papers_behind,
)
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])


def _today(session: Session, now: datetime) -> Any:
    settings = session.get(Setting, 1)
    return researcher_today(settings.time_zone if settings else "UTC", now)


def onboarding_context(request: Request, state: OnboardingState) -> dict[str, Any]:
    """The remaining onboarding steps as the templates show them."""
    gap = state.prerequisites_gap
    return {
        "onboarding": state,
        "gap_text": render_message(gap, translator(request)) if gap else None,
    }


def card_context(request: Request, session: Session) -> dict[str, Any]:
    """Everything the overview card template shows; the services decide every number."""
    now = datetime.now(UTC)
    with materialised(session):
        card = overview_card(session, now=now)
        numbers = counters(session, today=_today(session, now))
    return {
        "card": card,
        "counters": numbers,
        "spent_usd": micros_to_usd(card.spend.spent_micros),
        "budget_usd": micros_to_usd(card.spend.budget_micros),
        **onboarding_context(request, card.onboarding),
    }


@router.get("/overview")
def overview_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Render the overview card; it shows the remaining onboarding steps at the top while onboarding is open."""
    return render(request, "overview.html", show_nav=True, **card_context(request, session))


@router.get("/overview/list/{key}")
def overview_list(request: Request, key: str, session: Annotated[Session, Depends(get_session)]) -> Response:
    """List the papers behind one counter; an unknown key is not found, a bad filter is rejected."""
    try:
        counter = Counter(key)
    except ValueError as error:
        raise HTTPException(status_code=404) from error
    parsed = OverviewFilter.parse(dict(request.query_params), _today(session, datetime.now(UTC)))
    if isinstance(parsed, Message):
        raise HTTPException(status_code=400, detail=render_message(parsed, translator(request)))
    rows = papers_behind(session, counter, parsed)
    return render(request, "overview_list.html", show_nav=True, counter=counter.value, rows=rows)


_PREVIOUS = "prev_"
_FIELDS = ("period_start", "period_end", "category", "claim_id")


def filter_query(filters: OverviewFilter, **extra: str | None) -> str:
    """Query string that carries ``filters`` (and ``extra`` values) to a page that reads them."""
    values = {
        "period_start": filters.period_start.isoformat() if filters.period_start else None,
        "period_end": filters.period_end.isoformat() if filters.period_end else None,
        "category": filters.category,
        "claim_id": str(filters.claim_id) if filters.claim_id else None,
    } | extra
    return urlencode({name: value for name, value in values.items() if value})


def list_url(counter: Counter, filters: OverviewFilter, day: str | None = None, **extra: str | None) -> str:
    """Address of the list of papers behind a number; ``day`` narrows the period to one paper day."""
    if day:
        filters = OverviewFilter(date.fromisoformat(day), date.fromisoformat(day), filters.category, filters.claim_id)
    return f"/overview/list/{counter.value}?{filter_query(filters, **extra)}"


Row = tuple[str, list[tuple[int, str]]]
"""A chart table row: its label and its numbers, each with the address of the list behind it."""


def field_row(
    label: str, screened: int, direct: int, other: int, filters: OverviewFilter, day: str | None = None
) -> Row:
    return (
        label,
        [
            (screened, list_url(Counter.SCREENED, filters, day)),
            (direct, list_url(Counter.RELATED_ALL, filters, day)),
            (other, list_url(Counter.RELATED_OTHERWISE_ALL, filters, day)),
        ],
    )


def claim_row(label: str, trend: ClaimTrend | ClaimPoint, filters: OverviewFilter, day: str | None = None) -> Row:
    return (
        label,
        [
            (trend.supports, list_url(Counter.SUPPORTS, filters, day)),
            (trend.contradicts, list_url(Counter.CONTRADICTS, filters, day)),
            (trend.extends, list_url(Counter.EXTENDS, filters, day)),
        ],
    )


def _applied_filter(raw: Mapping[str, str | None], today: date) -> tuple[OverviewFilter, str | None]:
    """The filter to show: the requested one, or the previous one with the rule the request broke."""
    requested = OverviewFilter.parse(raw, today)
    if isinstance(requested, OverviewFilter):
        return requested, None
    previous = OverviewFilter.parse({name: raw.get(_PREVIOUS + name) for name in _FIELDS}, today)
    return (previous if isinstance(previous, OverviewFilter) else OverviewFilter()), requested.code


def _body_context(request: Request, session: Session) -> dict[str, Any]:
    today = researcher_today(getattr(request.state, "time_zone", "UTC"))
    filters, error_code = _applied_filter(request.query_params, today)
    with materialised(session, filters):
        field = field_series(session, filters)
        claims = claim_series(session, filters, today=today)
        methods = method_groups(session, filters, today=today)
    translations = translator(request)
    return {
        "filters": filters,
        "filter_error": render_message(Message(error_code), translations) if error_code else None,
        "options": filter_options(session),
        "day_rows": [
            field_row(point.day, point.screened, point.direct, point.other, filters, point.day)
            for point in field.totals
        ],
        "category_rows": [
            field_row(
                f"{point.day} · {point.category}",
                point.screened,
                point.direct,
                point.other,
                replace(filters, category=point.category),
                point.day,
            )
            for point in field.by_category
        ],
        "top_rows": [
            field_row(
                total.category, total.screened, total.direct, total.other, replace(filters, category=total.category)
            )
            for total in field.top_categories
        ],
        "methods": methods,
        "claims": [
            (
                trend,
                [
                    claim_row(point.day, point, replace(filters, claim_id=trend.claim_id), point.day)
                    for point in trend.days
                ],
                claim_row("", trend, replace(filters, claim_id=trend.claim_id))[1],
            )
            for trend in claims.claims
        ],
        "today": today.isoformat(),
    }


@router.get("/analytics")
def analytics(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """The analytics page: filter form, data tables and empty states, usable without JavaScript."""
    return render(request, "analytics.html", show_nav=True, **_body_context(request, session))


@router.get("/analytics/body")
def analytics_body(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """The analytics body alone, swapped in by HTMX when the filters are applied."""
    return render(request, "analytics_body.html", **_body_context(request, session))
