"""The activity journal page: model calls and job events of a period, with filters and totals."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from datetime import UTC, date, datetime
from io import StringIO
from threading import Lock
from typing import Annotated, Any
from urllib.parse import urlencode

from babel.support import Translations
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import PlainTextResponse, RedirectResponse, StreamingResponse
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.domain.errors import JournalInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.i18n import format_usd, researcher_today
from arxiv_scrubber.services.journal import (
    JournalFilter,
    JournalObject,
    JournalPage,
    check_period,
    format_amount,
    format_row,
    format_time,
    journal_events,
    journal_page,
    journal_totals,
    journal_zone,
    model_options,
    row_objects,
)
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import _, render_message
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

ACTION_KINDS = (
    "digest_run",
    "analyse_now",
    "run_now",
    "evaluation",
    "initial_review",
    "period_search",
    "import",
    "draft_extraction",
    "paper_question",
    "connection_test",
)
_PREVIOUS = "prev_"
_NARROWING = ("action_id", "paper", "connection", "outcome", "legacy")
_EXPORT_PAGE_SIZE = 1_000
_export_lock = Lock()

_ACTION_NAMES = {
    "digest_run": _("Digest run"),
    "analyse_now": _("Analyse now"),
    "run_now": _("Run now"),
    "evaluation": _("Evaluation"),
    "initial_review": _("Initial review"),
    "period_search": _("Search by period"),
    "import": _("Import"),
    "draft_extraction": _("Draft extraction"),
    "paper_question": _("Paper question"),
    "connection_test": _("Connection test"),
}
_ATTEMPT_NAMES = {"retry": _("retry"), "repair": _("repaired reply"), "switch": _("switch to another model")}
_COST_SOURCES = {
    "reported": _("reported by the provider"),
    "estimate": _("estimate — the provider gave no price"),
    "unsourced": _("source not recorded"),
    "counted_not_priced": _("counted, not priced"),
    "billed_on_free_connection": _("billed on a free connection"),
    "interrupted": _("interrupted — the provider may have billed it, not included in the total"),
    "not_billed": _("not billed"),
    "not_settled": _("not settled yet"),
}
_CSV_COLUMNS = (
    _("Time"),
    _("Action"),
    _("Concerns"),
    _("Connection and model"),
    _("Provider address"),
    _("Sent"),
    _("Tokens"),
    _("Cost"),
    _("Duration and outcome"),
)
_COMPOSITION_NAMES = {
    "abstract": _("abstract"),
    "full_text": _("full text"),
    "title": _("title"),
    "claim": _("claim"),
    "topic": _("topic"),
    "draft_part": _("draft part"),
    "question": _("question"),
    "paper_card": _("paper card"),
    "probe": _("probe"),
}
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _day(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def _number(value: str | None) -> int | None:
    return int(value) if value and value.isascii() and value.isdecimal() else None


def _filter(params: dict[str, str], start: date, end: date) -> JournalFilter:
    action = params.get("action")
    return JournalFilter(
        start,
        end,
        action_kind=action if action in ACTION_KINDS else None,
        action_id=_number(params.get("action_id")),
        model=params.get("model") or None,
        connection_id=_number(params.get("connection")),
        outcome=params.get("outcome") or None,
        paper_id=_number(params.get("paper")),
        legacy=params.get("legacy") == "1",
    )


def _query(journal_filter: JournalFilter, **extra: str | None) -> str:
    """The filter as a query string, so a view can be bookmarked and linked."""
    values = {
        "from": journal_filter.start.isoformat(),
        "to": journal_filter.end.isoformat(),
        "action": journal_filter.action_kind,
        "action_id": journal_filter.action_id,
        "model": journal_filter.model,
        "connection": journal_filter.connection_id,
        "outcome": journal_filter.outcome,
        "paper": journal_filter.paper_id,
        "legacy": "1" if journal_filter.legacy else None,
        **extra,
    }
    return urlencode({key: value for key, value in values.items() if value is not None})


def _address(url: str | None) -> str | None:
    """Protocol, server and path only: parameters could carry a key."""
    return url.split("?")[0].split("#")[0] if url else None


def _context(request: Request, session: Session) -> tuple[dict[str, Any], int]:
    settings = session.get(Setting, 1)
    zone = journal_zone(session)
    today = researcher_today(settings.time_zone if settings else "UTC", datetime.now(UTC))
    params = dict(request.query_params)
    start, end = _day(params.get("from")) or today, _day(params.get("to")) or today
    error: Message | None = None
    if any(params.get(name) and _day(params[name]) is None for name in ("from", "to")):
        error = Message("journal.period_invalid")
    else:
        try:
            check_period(start, end, today)
        except JournalInvalid as problem:
            error = problem.message
    status_code = 200
    shown = _filter(params, start, end)
    if error is not None:
        status_code = 422
        previous_start = _day(params.get(_PREVIOUS + "from")) or today
        previous_end = _day(params.get(_PREVIOUS + "to")) or today
        try:
            check_period(previous_start, previous_end, today)
        except JournalInvalid:
            previous_start = previous_end = today
        shown = _filter(params, previous_start, previous_end)
    page = journal_page(session, shown, params.get("after") if error is None else None)
    totals = journal_totals(session, shown)
    objects = row_objects(session, page.rows)
    return {
        "filters": shown,
        "form_start": params.get("from", "") if error else shown.start.isoformat(),
        "form_end": params.get("to", "") if error else shown.end.isoformat(),
        "error": render_message(error, translator(request)) if error else None,
        "export_error": _export_message(params.get("export_error"), request),
        "today": today.isoformat(),
        "action_kinds": ACTION_KINDS,
        "models": model_options(session, shown),
        "narrowed": any(
            getattr(shown, name) for name in ("action_id", "paper_id", "connection_id", "outcome", "legacy")
        ),
        "clear_query": _query(JournalFilter(shown.start, shown.end, shown.action_kind, model=shown.model)),
        "export_query": _query(shown),
        "rows": _rows(page, zone, objects),
        "older_query": _query(shown, after=page.next_after) if page.next_after else None,
        "events": [(format_time(event.at, zone), event) for event in journal_events(session, shown)],
        "totals": totals,
        "money": format_amount(totals.total.money_micros),
        "format_amount": format_amount,
        "zone_label": format_time(datetime.now(UTC).isoformat(), zone).rsplit(" ", 1)[1],
        "legacy_query": _query(JournalFilter(shown.start, shown.end), legacy="1"),
    }, status_code


def _export_message(value: str | None, request: Request) -> str | None:
    messages = {
        "busy": Message("journal.export_busy"),
        "empty": Message("journal.export_empty"),
    }
    return render_message(messages[value], translator(request)) if value in messages else None


def _rows(page: JournalPage, zone: Any, objects: dict[int, JournalObject]) -> list[dict[str, Any]]:
    formatted = []
    for row in page.rows:
        shown = format_row(row, zone)
        obj = objects.get(row.action_id) if row.action_id is not None else None
        formatted.append(
            {
                "time": shown.time,
                "amount": shown.amount,
                "row": row,
                "object": obj,
                "address": _address(row.provider_url),
                "object_time": format_time(obj.text, zone)
                if obj is not None and obj.kind == "question" and obj.text
                else None,
            }
        )
    return formatted


def _export_filter(request: Request, session: Session) -> tuple[JournalFilter | None, Response | None]:
    """Validate export input without rendering the journal page or its totals."""
    settings = session.get(Setting, 1)
    today = researcher_today(settings.time_zone if settings else "UTC", datetime.now(UTC))
    params = dict(request.query_params)
    start, end = _day(params.get("from")) or today, _day(params.get("to")) or today
    if any(params.get(name) and _day(params[name]) is None for name in ("from", "to")):
        return None, PlainTextResponse('Enter "From" and "To" as dates, for example 2026-12-17.', status_code=422)
    try:
        check_period(start, end, today)
    except JournalInvalid as problem:
        return None, PlainTextResponse(render_message(problem.message, translator(request)), status_code=422)
    return _filter(params, start, end), None


def _export_error(journal_filter: JournalFilter, message: str) -> RedirectResponse:
    """Return an export error to the filtered journal page as a visible message."""
    return RedirectResponse(f"/journal?{_query(journal_filter, export_error=message)}", status_code=303)


def _csv_value(values: list[str]) -> str:
    """Use the standard writer so titles and addresses remain spreadsheet-safe cells."""
    output = StringIO(newline="")
    csv.writer(output).writerow([_csv_cell(value) for value in values])
    return output.getvalue()


def _csv_cell(value: str) -> str:
    return f"'{value}" if value.startswith(_FORMULA_PREFIXES) else value


def _csv_concerns(row: Any, obj: JournalObject | None, zone: Any, translations: Translations) -> str:
    if row.papers:
        return "; ".join(f"{paper.arxiv_id} {_csv_cell(paper.title)}" for paper in row.papers)
    if obj is None or obj.kind == "none":
        return "—"
    if obj.paper is not None:
        return f"{obj.paper.arxiv_id} {_csv_cell(obj.paper.title)}"
    if obj.kind == "question" and obj.text:
        return translations.gettext("Question asked %(time)s") % {"time": format_time(obj.text, zone)}
    if obj.kind == "draft":
        return translations.gettext("Draft %(number)s") % {"number": obj.number} if obj.number is not None else "—"
    if obj.kind in ("review", "search") and obj.start and obj.end:
        message = "Initial review %(start)s – %(end)s" if obj.kind == "review" else "Search %(start)s – %(end)s"
        return translations.gettext(message) % {"start": obj.start, "end": obj.end}
    if obj.kind == "connection" and obj.text:
        return translations.gettext("Connection %(name)s") % {"name": obj.text}
    if obj.kind == "announcement" and obj.text:
        return translations.gettext("Announcement %(date)s") % {"date": obj.text}
    if obj.kind == "import" and obj.number is not None:
        return translations.gettext("Import %(number)s") % {"number": obj.number}
    return "—"


def _csv_row(row: Any, obj: JournalObject | None, zone: Any, language: str, translations: Translations) -> list[str]:
    gettext = translations.gettext
    shown = format_row(row, zone)
    if row.action_kind:
        action = gettext(_ACTION_NAMES.get(row.action_kind, row.action_kind))
    else:
        action = f"{gettext('Recorded before the journal')} · {row.stage}"
    if row.attempt_kind in _ATTEMPT_NAMES:
        action = f"{action} ({gettext(_ATTEMPT_NAMES[row.attempt_kind])})"
    sent = "; ".join(
        gettext("%(kind)s ×%(count)s, %(chars)s characters")
        % {"kind": gettext(_COMPOSITION_NAMES.get(kind, kind)), "count": count, "chars": chars}
        for kind, count, chars in row.composition
    )
    input_tokens = (
        gettext("in %(count)s") % {"count": row.input_tokens} if row.input_tokens is not None else gettext("in —")
    )
    output_tokens = (
        gettext("out %(count)s") % {"count": row.output_tokens} if row.output_tokens is not None else gettext("out —")
    )
    source = gettext(_COST_SOURCES[row.cost_source.value])
    if shown.amount is not None:
        cost = f"{gettext('%(amount)s USD') % {'amount': format_usd(shown.amount, language)}} ({source})"
    else:
        cost = source
    duration = (
        gettext("%(seconds)s s") % {"seconds": f"{row.duration_ms / 1000:.1f}"} if row.duration_ms is not None else "—"
    )
    outcome = row.outcome or "—"
    if row.provider_status and row.outcome != "ok":
        outcome += f" ({gettext('provider status %(status)s') % {'status': row.provider_status}})"
    return [
        shown.time,
        action,
        _csv_concerns(row, obj, zone, translations),
        f"{row.connection_label or '—'} · {row.model}",
        _address(row.provider_url) or "—",
        sent or gettext("not recorded"),
        f"{input_tokens} · {output_tokens}",
        cost,
        f"{duration} · {outcome}",
    ]


def _csv_stream(
    session: Session, journal_filter: JournalFilter, language: str, translations: Translations
) -> Iterator[str]:
    """Read the journal in keyset pages while the response owns the export slot."""
    yield _csv_value([translations.gettext(column) for column in _CSV_COLUMNS])
    after: str | None = None
    zone = journal_zone(session)
    while True:
        page = journal_page(session, journal_filter, after, page_size=_EXPORT_PAGE_SIZE)
        objects = row_objects(session, page.rows)
        yield "".join(
            _csv_value(
                _csv_row(
                    row, objects.get(row.action_id) if row.action_id is not None else None, zone, language, translations
                )
            )
            for row in page.rows
        )
        if page.next_after is None:
            return
        after = page.next_after


@router.get("/journal")
def journal(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """The journal page; an HTMX request gets the body alone, and a bad period keeps the previous rows (422)."""
    context, status_code = _context(request, session)
    template = "journal_body.html" if request.headers.get("HX-Request") else "journal.html"
    return render(request, template, status_code=status_code, show_nav=True, **context)


@router.get("/journal/export")
def export_journal(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Stream the complete filtered journal while allowing only one export per application instance."""
    journal_filter, error = _export_filter(request, session)
    if error is not None:
        return error
    if journal_filter is None:
        return PlainTextResponse("nothing to export for this filter", status_code=422)
    if not _export_lock.acquire(blocking=False):
        return _export_error(journal_filter, "busy")
    try:
        first_page = journal_page(session, journal_filter)
    except Exception:
        _export_lock.release()
        raise
    if not first_page.rows:
        _export_lock.release()
        return _export_error(journal_filter, "empty")
    filename = f"journal-{journal_filter.start.isoformat()}-{journal_filter.end.isoformat()}.csv"
    return StreamingResponse(
        _csv_stream(session, journal_filter, getattr(request.state, "lang", "en"), translator(request)),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        background=BackgroundTask(_export_lock.release),
    )
