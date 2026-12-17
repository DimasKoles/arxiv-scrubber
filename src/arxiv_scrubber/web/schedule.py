"""Run schedule page and validation (AC-12)."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime, time, timedelta
from types import SimpleNamespace
from typing import Annotated
from zoneinfo import TZPATH, ZoneInfo, ZoneInfoNotFoundError

from babel.dates import format_date
from fastapi import APIRouter, Depends, Form, Query, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import AnnouncementPaper, Job
from arxiv_scrubber.domain.arxiv_calendar import PublicationTimes, publication_times
from arxiv_scrubber.services.actions import close_action, open_action
from arxiv_scrubber.services.estimates import estimate
from arxiv_scrubber.services.schedule import ScheduleSettings, next_run_time, run_now
from arxiv_scrubber.web.confirmation import confirmation_required
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.estimates import next_run_estimate
from arxiv_scrubber.web.settings import load_settings
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

_TIME_PATTERN = re.compile(r"\d{2}:\d{2}\Z")
_MAX_RUN_TIMES = 4
_ANNOUNCEMENT_WEEKDAYS = frozenset({0, 1, 2, 3, 6})
_AVAILABILITY_URL = "https://info.arxiv.org/help/availability.html"


def _schedule_values(run_times: list[str], time_zone: str) -> dict[str, object]:
    return {"run_times": run_times, "time_zone": time_zone}


def _stored_values(settings_run_times: str, time_zone: str) -> dict[str, object]:
    return _schedule_values(json.loads(settings_run_times), time_zone)


def _validate(request: Request, run_times: list[str], time_zone: str) -> tuple[dict[str, str], list[str], str]:
    """Validate and normalize the 1–4 local daily times and IANA zone."""
    _ = translator(request).gettext
    values = [value.strip() for value in run_times if value.strip()]
    errors: dict[str, str] = {}
    if not 1 <= len(values) <= _MAX_RUN_TIMES:
        errors["run_times"] = _("Choose one to four daily run times.")
    elif any(not _TIME_PATTERN.fullmatch(value) or _invalid_clock(value) for value in values):
        errors["run_times"] = _("Enter each run time as HH:MM.")
    elif len(set(values)) != len(values):
        errors["run_times"] = _("Run times must be different.")
    normalized_times = sorted(values)

    zone = time_zone.strip()
    try:
        zone = _canonical_zone(zone)
    except (ZoneInfoNotFoundError, ValueError):
        errors["time_zone"] = _("Choose a valid time zone.")
    return errors, normalized_times, zone


def _canonical_zone(value: str) -> str:
    """Use the installed zoneinfo database's canonical path when it exposes one."""
    zone = ZoneInfo(value)
    for root in TZPATH:
        candidate = os.path.join(root, value)
        if os.path.isfile(candidate):
            resolved = os.path.realpath(candidate)
            if resolved.startswith(f"{root}{os.sep}"):
                return os.path.relpath(resolved, root)
    return zone.key


def _invalid_clock(value: str) -> bool:
    try:
        time.fromisoformat(value)
    except ValueError:
        return True
    return False


def _upcoming_publications(now: datetime, time_zone: str) -> list[PublicationTimes]:
    eastern_day = now.astimezone(ZoneInfo("America/New_York")).date()
    evenings: list[PublicationTimes] = []
    for offset in range(14):
        evening = eastern_day + timedelta(days=offset)
        if evening.weekday() not in _ANNOUNCEMENT_WEEKDAYS:
            continue
        times = publication_times(evening, time_zone)
        if times.announced_at >= now:
            evenings.append(times)
        if len(evenings) == 5:
            return evenings
    raise AssertionError("two weeks must contain five arXiv announcement evenings")


def _when(request: Request, value: datetime, *, with_year: bool = False) -> str:
    """Format a moment with the interface language's weekday and month names and the zone's own abbreviation."""
    language = getattr(request.state, "lang", "en")
    pattern = "EEEE, dd MMMM y" if with_year else "EEEE, dd MMMM"
    date = format_date(value, pattern, locale=language)
    return translator(request).gettext("%(date)s at %(time)s") % {"date": date, "time": f"{value:%H:%M %Z}"}


def _next_run_line(request: Request, settings: ScheduleSettings, now: datetime) -> str:
    next_run = next_run_time(settings, now).astimezone(ZoneInfo(settings.time_zone))
    return _when(request, next_run, with_year=True)


@router.get("/schedule/next-run")
def preview_next_run(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    run_times: Annotated[list[str] | None, Query(alias="run_times[]")] = None,
    time_zone: str = "",
) -> Response:
    """Return the next run for unsaved form values without changing the schedule."""
    errors, times, zone = _validate(request, run_times or [], time_zone)
    if errors:
        return Response("", status_code=204)
    preview = SimpleNamespace(run_times=json.dumps(times), time_zone=zone)
    line = _next_run_line(request, preview, datetime.now(UTC))
    text = translator(request).gettext("Next planned run: %(when)s") % {"when": line}
    return render(request, "estimates/next_run.html", line=text, next_run_estimate=next_run_estimate(session))


def _page(
    request: Request,
    session: Session,
    *,
    values: dict[str, object],
    errors: dict[str, str],
    status_code: int = 200,
    saved: bool = False,
    run_now_count: int | None = None,
    run_now_papers: int = 0,
) -> Response:
    settings = load_settings(session)
    now = datetime.now(UTC)
    # First-visit hint only: the stored defaults cannot be told apart from a deliberate 05:30 UTC save.
    browser_time_zone_prefill = settings.run_times == '["05:30"]' and settings.time_zone == "UTC"
    translations = translator(request)
    flash = [("info", translations.gettext("Schedule saved."))] if saved else []
    if run_now_count is not None:
        message = translations.ngettext(
            "Run now started %(count)s announcement with %(papers)s paper.",
            "Run now started %(count)s announcements with %(papers)s papers.",
            run_now_count,
        )
        flash.append(("info", message % {"count": run_now_count, "papers": run_now_papers}))
    return render(
        request,
        "schedule.html",
        status_code=status_code,
        show_nav=True,
        flash=flash,
        values=values,
        errors=errors,
        next_run=_next_run_line(request, settings, now),
        next_run_estimate=next_run_estimate(session, now),
        publications=[
            {"announced": _when(request, times.announced_at), "feed": _when(request, times.feed_refresh_at)}
            for times in _upcoming_publications(now, settings.time_zone)
        ],
        availability_url=_AVAILABILITY_URL,
        browser_time_zone_prefill=browser_time_zone_prefill,
        run_now_count=run_now_count,
    )


@router.get("/schedule")
def schedule_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show the saved daily run times and arXiv's local publication schedule."""
    settings = load_settings(session)
    return _page(request, session, values=_stored_values(settings.run_times, settings.time_zone), errors={})


@router.post("/schedule")
def save_schedule(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    run_times: Annotated[list[str] | None, Form(alias="run_times[]")] = None,
    time_zone: Annotated[str, Form()] = "",
) -> Response:
    """Save a validated local-time schedule."""
    submitted_times = run_times or []
    errors, normalized_times, normalized_zone = _validate(request, submitted_times, time_zone)
    values = _schedule_values(submitted_times, time_zone)
    if errors:
        return _page(request, session, values=values, errors=errors, status_code=422)
    settings = load_settings(session)
    settings.run_times = json.dumps(normalized_times)
    settings.time_zone = normalized_zone
    settings.updated_at = utcnow_iso()
    session.commit()
    request.session["time_zone"] = normalized_zone
    return _page(request, session, values=_stored_values(settings.run_times, settings.time_zone), errors={}, saved=True)


@router.post("/schedule/run-now")
def schedule_run_now(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    confirmed: Annotated[str, Form()] = "",
    confirmed_upper: Annotated[str, Form()] = "",
    confirmed_shortfall: Annotated[str, Form()] = "",
) -> Response:
    """Make waiting paid digest jobs runnable now (ADR-0021)."""
    planned = estimate(session, "run_now", now=datetime.now(UTC))
    if response := confirmation_required(
        request,
        planned,
        load_settings(session),
        "/schedule/run-now",
        confirmed=confirmed,
        confirmed_upper=confirmed_upper,
        confirmed_shortfall=confirmed_shortfall,
    ):
        return response
    queued = session.scalars(
        select(Job).where(Job.type == "screen", Job.status == "queued", Job.next_run_at > utcnow_iso())
    ).all()
    announcement_ids = {
        payload.get("announcement_id")
        for job in queued
        if isinstance((payload := json.loads(job.payload)), dict) and isinstance(payload.get("announcement_id"), int)
    }
    paper_count = (
        session.scalar(
            select(func.count())
            .select_from(AnnouncementPaper)
            .where(AnnouncementPaper.announcement_id.in_(announcement_ids))
        )
        if announcement_ids
        else 0
    )
    action = open_action(session, "run_now", "button")
    moved = run_now(session, action_id=action.id)
    if moved == 0:
        close_action(session, action.id, "finished", unit_count=0)
    session.commit()
    settings = load_settings(session)
    return _page(
        request,
        session,
        values=_stored_values(settings.run_times, settings.time_zone),
        errors={},
        run_now_count=moved,
        run_now_papers=int(paper_count or 0),
    )
