"""Historical-search form, status polling, and ranked results."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Paper, Screening, Search
from arxiv_scrubber.domain.errors import InvalidPeriod, PeriodTooLong, SearchInvalid
from arxiv_scrubber.domain.relevance import Relation, below_threshold_reason
from arxiv_scrubber.services.actions import latest_action_id
from arxiv_scrubber.services.estimates import estimate, recent_announcement_papers
from arxiv_scrubber.services.ranking import shown_relevance
from arxiv_scrubber.services.search import start_search
from arxiv_scrubber.web.confirmation import confirmation_required
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.groups import arrange, group_of
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.model_notice import model_notice
from arxiv_scrubber.web.revision import original_month, replaced_paper_ids
from arxiv_scrubber.web.settings import load_settings
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])


@dataclass(frozen=True)
class SearchEntry:
    paper_id: int
    arxiv_id: str
    title: str
    reason: str | None
    score: int | None
    shown_score: int
    status: str | None
    screening_id: int
    group: str
    below_threshold_reason: str | None = None
    topic_score: int | None = None
    method_score: int | None = None
    mark: str | None = None
    revised_version: int | None = None
    first_submitted: date | None = None


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _below_threshold_reason(screening: Screening) -> str | None:
    if screening.grp != "none" or screening.relation is None:
        return None
    reason = below_threshold_reason(
        Relation(screening.relation),
        screening.topic_score or 0,
        screening.method_score or 0,
        method_category=False,
    )
    return reason.value if reason is not None else None


def _form_page(
    request: Request, session: Session, values: dict[str, str], errors: dict[str, str], *, status_code: int = 200
) -> Response:
    searches = list(session.scalars(select(Search).order_by(Search.created_at.desc(), Search.id.desc())))
    return render(
        request,
        "search.html",
        status_code=status_code,
        show_nav=True,
        values=values,
        errors=errors,
        searches=searches,
        model_notice=model_notice(request, session, "search", "screen"),
    )


@router.get("/search")
def search_form(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show a period form and every prior search."""
    return _form_page(request, session, {"period_start": "", "period_end": ""}, {})


@router.post("/search")
def create_search(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    period_start: Annotated[str, Form()] = "",
    period_end: Annotated[str, Form()] = "",
    confirmed: Annotated[str, Form()] = "",
    confirmed_upper: Annotated[str, Form()] = "",
    confirmed_shortfall: Annotated[str, Form()] = "",
) -> Response:
    """Start a validated historical search and send the Researcher to its result."""
    values = {"period_start": period_start, "period_end": period_end}
    start, end = _parse_date(period_start), _parse_date(period_end)
    gettext = translator(request).gettext
    if start is None or end is None:
        errors = {
            name: gettext("Enter a date in YYYY-MM-DD format.")
            for name, value in values.items()
            if _parse_date(value) is None
        }
        return _form_page(request, session, values, errors, status_code=422)
    announcement_days = sum(
        1 for offset in range((end - start).days + 1) if (start + timedelta(days=offset)).weekday() < 5
    )
    planned = estimate(
        session,
        "period_search",
        now=datetime.now(UTC),
        units=announcement_days * recent_announcement_papers(session),
    )
    if response := confirmation_required(
        request,
        planned,
        load_settings(session),
        "/search",
        confirmed=confirmed,
        confirmed_upper=confirmed_upper,
        confirmed_shortfall=confirmed_shortfall,
        fields={"period_start": period_start, "period_end": period_end},
    ):
        return response
    try:
        search = start_search(session, start, end, now=datetime.now(UTC))
    except PeriodTooLong as error:
        return _form_page(
            request,
            session,
            values,
            {"period_end": render_message(error.message, translator(request))},
            status_code=422,
        )
    except InvalidPeriod as error:
        return _form_page(
            request,
            session,
            values,
            {"period_end": render_message(error.message, translator(request))},
            status_code=422,
        )
    except SearchInvalid as error:
        # The notice above the form already names the missing model and links to the Connections page.
        if error.message.code == "model.role_unavailable":
            return _form_page(request, session, values, {}, status_code=422)
        return _form_page(
            request,
            session,
            values,
            {"period_end": render_message(error.message, translator(request))},
            status_code=422,
        )
    session.commit()
    return RedirectResponse(f"/search/{search.id}", status_code=303)


def _entries(session: Session, search_id: int) -> list[SearchEntry]:
    rows = session.execute(
        select(Screening, Paper).join(Paper, Paper.id == Screening.paper_id).where(Screening.search_id == search_id)
    ).all()
    similarity = {screening.id: screening.rank_similarity for screening, _ in rows}
    replaced = replaced_paper_ids(session, {paper.id for _, paper in rows})
    entries = [
        SearchEntry(
            paper_id=paper.id,
            arxiv_id=paper.arxiv_id,
            title=paper.title,
            reason=screening.reason,
            score=screening.score,
            shown_score=screening.score if screening.score is not None else shown_relevance(screening.rank_similarity),
            status="budget reached" if screening.status == "ranked_only_budget" else None,
            screening_id=screening.id,
            group=group_of(screening.grp),
            below_threshold_reason=_below_threshold_reason(screening),
            topic_score=screening.topic_score,
            method_score=screening.method_score,
            revised_version=screening.paper_version if paper.id in replaced else None,
            first_submitted=original_month(paper.arxiv_id) if paper.id in replaced else None,
        )
        for screening, paper in rows
    ]
    # model-scored rows first; ranked-only rows keep their raw similarity order (shown_score saturates)
    entries.sort(
        key=lambda entry: (
            entry.score is None,
            -(entry.score if entry.score is not None else similarity[entry.screening_id]),
            -entry.screening_id,
        )
    )
    return arrange(entries)


def _result_context(session: Session, search: Search) -> tuple[list[SearchEntry], bool, bool]:
    entries = _entries(session, search.id)
    return (
        entries,
        any(entry.status == "budget reached" for entry in entries),
        search.status in {"queued", "running"},
    )


@router.get("/search/{search_id}")
def search_result(request: Request, search_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Render a search result or its small polling fragment for HTMX."""
    search = session.get(Search, search_id)
    if search is None:
        raise HTTPException(status_code=404)
    entries, budget_reached, running = _result_context(session, search)
    if request.headers.get("HX-Request"):
        return render(
            request,
            "search_status.html",
            search=search,
            entries=entries,
            running=running,
            action_id=latest_action_id(session, "period_search", "search", search.id),
        )
    return render(
        request,
        "search_result.html",
        show_nav=True,
        search=search,
        entries=entries,
        budget_reached=budget_reached,
        running=running,
        action_id=latest_action_id(session, "period_search", "search", search.id),
    )
