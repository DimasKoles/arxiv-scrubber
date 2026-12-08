"""Status page: last announcements, digest delay, spend, reachability and failed jobs (SCR-12)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated
from zoneinfo import ZoneInfo

from babel.support import Translations
from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Announcement,
    AnnouncementPaper,
    Job,
    Paper,
    PaperVersion,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Screening,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.domain.budget import micros_to_usd
from arxiv_scrubber.domain.schedule import expected_announce_date, is_announce_day, previous_announce_date
from arxiv_scrubber.services.budget import committed_micros
from arxiv_scrubber.services.schedule import late_runs, next_run_time
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.settings import load_settings
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_PROVIDER_ERROR_PREFIX = "provider:"
_FAILED_JOBS_SHOWN = 50
_PAUSED_JOBS_SHOWN = 20
_RETRYING_JOBS_SHOWN = 50


@dataclass(frozen=True)
class Reachability:
    text: str
    unreachable: bool = False


@dataclass(frozen=True)
class AnnouncementLine:
    category: str
    announce_date: str
    status: str
    delay: str | None
    note: str | None = None
    restored: bool = False


def safe_job_error(error: str | None, translations: Translations) -> str:
    """Return a fixed user-facing reason without exposing stored exception details."""
    if error in {"ArxivUnavailable", "arXiv unavailable"}:
        return translations.gettext("arXiv unavailable")
    if error in {"ProviderUnavailable", "provider unavailable"} or (error or "").startswith("provider:"):
        return translations.gettext("Provider unavailable")
    if error in {"ModelRoleUnavailable", "CliModelUnavailable", "model not available"}:
        return translations.gettext("Model not available")
    return translations.gettext("Stopped")


def format_delay(published_at: str | None, ready_at: str | None) -> str | None:
    """Return the digest delay as ``1h12m``, or ``None`` when either time is unknown."""
    if not published_at or not ready_at:
        return None
    seconds = (
        datetime.strptime(ready_at, _TIME_FORMAT) - datetime.strptime(published_at, _TIME_FORMAT)
    ).total_seconds()
    minutes = max(0, int(seconds // 60))
    return f"{minutes // 60}h{minutes % 60:02d}m"


def _announcement_lines(session: Session, now: datetime) -> list[AnnouncementLine]:
    latest = (
        select(Announcement.category, func.max(Announcement.announce_date).label("day"))
        .group_by(Announcement.category)
        .subquery()
    )
    rows = session.scalars(
        select(Announcement)
        .join(latest, (Announcement.category == latest.c.category) & (Announcement.announce_date == latest.c.day))
        .order_by(Announcement.category)
    )
    announcement_rows = list(rows)
    lines = [
        AnnouncementLine(
            row.category,
            row.announce_date,
            row.status,
            format_delay(row.published_at, row.ready_at),
            row.last_error,
            row.source == "backfill",
        )
        for row in announcement_rows
    ]
    return lines + _not_fetched_lines(session, now, announcement_rows)


def _not_fetched_lines(session: Session, now: datetime, announcements: list[Announcement]) -> list[AnnouncementLine]:
    """Show subscribed dates outside the five-day recovery window that have no stored result."""
    expected = expected_announce_date(now)
    oldest_recoverable = expected
    for _ in range(4):
        oldest_recoverable = previous_announce_date(oldest_recoverable)
    categories = list(session.scalars(select(ProfileCategory.category)))
    if session.scalar(select(ProfileTopic.id).where(ProfileTopic.kind == "method").limit(1)) is not None:
        categories += session.scalars(select(ProfileMethodCategory.category))
    created_at = {
        row.category: date.fromisoformat(row.created_at[:10]) for row in session.scalars(select(ProfileCategory))
    }
    created_at.update(
        {
            row.category: date.fromisoformat(row.created_at[:10])
            for row in session.scalars(select(ProfileMethodCategory))
        }
    )
    stored = {
        (row.category, row.announce_date)
        for row in session.scalars(select(Announcement).where(Announcement.category.in_(set(categories))))
    }
    lines: list[AnnouncementLine] = []
    for category in sorted(set(categories)):
        current = created_at.get(category, oldest_recoverable)
        while current < oldest_recoverable:
            if is_announce_day(current) and (category, current.isoformat()) not in stored:
                lines.append(AnnouncementLine(category, current.isoformat(), "not_fetched", None))
            current += timedelta(days=1)
    return lines


def _waiting_papers(session: Session, job: Job, translations: Translations) -> str:
    """Describe the papers a paused digest job holds back: an announcement's batch or one paper."""
    payload = json.loads(job.payload)
    if job.type == "screen":
        announcement_id = payload.get("announcement_id")
        announcement = None if announcement_id is None else session.get(Announcement, announcement_id)
        if announcement is None:
            return translations.gettext("papers of one announcement")
        count = session.scalar(
            select(func.count())
            .select_from(AnnouncementPaper)
            .where(AnnouncementPaper.announcement_id == announcement.id)
        )
        return translations.ngettext(
            "%(count)s paper of %(category)s on %(date)s",
            "%(count)s papers of %(category)s on %(date)s",
            count or 0,
        ) % {"count": count, "category": announcement.category, "date": announcement.announce_date}
    paper = session.scalar(
        select(Paper)
        .join(PaperVersion, PaperVersion.paper_id == Paper.id)
        .join(Screening, Screening.paper_id == Paper.id)
        .where(PaperVersion.id == payload.get("paper_version_id"), Screening.id == payload.get("screening_id"))
    )
    return translations.gettext("one paper") if paper is None else f"{paper.arxiv_id} {paper.title}"


def paused_lines(session: Session, translations: Translations) -> list[str]:
    """List the paused digest jobs with their reason and the papers waiting behind each."""
    _ = translations.gettext
    reasons = {
        "limit_reached": _("the model limit was reached"),
        "signed_out": _("the subscription sign-in expired"),
    }
    jobs = session.scalars(
        select(Job).where(Job.paused_reason.is_not(None)).order_by(Job.next_run_at, Job.id).limit(_PAUSED_JOBS_SHOWN)
    )
    return [
        f"{_waiting_papers(session, job, translations)} — "
        f"{reasons.get(job.paused_reason or '', _('the model is not available'))}"
        for job in jobs
    ]


def arxiv_reachability(session: Session, translations: Translations) -> Reachability:
    """arXiv is unreachable while the latest announcement row is ``unavailable``."""
    latest = session.scalar(select(Announcement).order_by(Announcement.created_at.desc(), Announcement.id.desc()))
    if latest is None:
        return Reachability(translations.gettext("unknown"))
    if latest.status == "unavailable":
        reason = latest.last_error or translations.gettext("no reason recorded")
        return Reachability(translations.gettext("unreachable: %(reason)s") % {"reason": reason}, unreachable=True)
    return Reachability(translations.gettext("reachable"))


def provider_reachability(session: Session, translations: Translations) -> Reachability:
    """The provider is reachable when its newest signal is a settled spend entry, not a provider failure."""
    settled = session.scalar(
        select(SpendEntry.settled_at)
        .where(SpendEntry.status == "settled", SpendEntry.settled_at.is_not(None))
        .order_by(SpendEntry.settled_at.desc())
        .limit(1)
    )
    failed = session.execute(
        select(Job.finished_at, Job.created_at, Job.last_error)
        .where(Job.status == "failed", Job.last_error.like(f"{_PROVIDER_ERROR_PREFIX}%"))
        .order_by(func.coalesce(Job.finished_at, Job.created_at).desc(), Job.id.desc())
        .limit(1)
    ).first()
    if settled is None and failed is None:
        return Reachability(translations.gettext("unknown"))
    if failed is None:
        return Reachability(translations.gettext("reachable"))
    failed_at = failed.finished_at or failed.created_at
    if settled is not None and settled > failed_at:
        return Reachability(translations.gettext("reachable"))
    reason = failed.last_error.removeprefix(_PROVIDER_ERROR_PREFIX).strip()
    return Reachability(translations.gettext("unreachable: %(reason)s") % {"reason": reason}, unreachable=True)


def next_run_line(settings: Setting, now: datetime) -> str:
    """Return the next run time as ``2026-01-05 05:30 Europe/Berlin`` in the researcher's time zone."""
    local = next_run_time(settings, now).astimezone(ZoneInfo(settings.time_zone))
    return f"{local:%Y-%m-%d %H:%M} {settings.time_zone}"


def retry_time(job: Job, settings: Setting) -> str:
    """Format a queued retry's scheduled time in the researcher's local time."""
    when = datetime.strptime(job.next_run_at, _TIME_FORMAT).replace(tzinfo=UTC)
    local = when.astimezone(ZoneInfo(settings.time_zone))
    return f"{local:%Y-%m-%d %H:%M} {settings.time_zone}"


def late_run_lines(session: Session, translations: Translations) -> list[str]:
    """Describe each recent run that started more than five minutes after its run time."""
    return [
        translations.gettext("run due %(due)s started %(started)s")
        % {"due": job.scheduled_for, "started": job.locked_at}
        for job in late_runs(session)
    ]


@router.get("/status")
def status_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show what the system did: announcements, spend, reachability and dead-lettered jobs."""
    settings = load_settings(session)
    today = datetime.now(UTC).date().isoformat()
    translations = translator(request)
    arxiv = arxiv_reachability(session, translations)
    provider = provider_reachability(session, translations)
    failed_jobs = session.scalars(
        select(Job)
        .where(Job.status == "failed")
        .order_by(func.coalesce(Job.finished_at, Job.created_at).desc(), Job.id.desc())
        .limit(_FAILED_JOBS_SHOWN)
    ).all()
    retrying_jobs = session.scalars(
        select(Job)
        .where(Job.status == "queued", Job.attempts > 0, Job.last_error.is_not(None))
        .order_by(Job.next_run_at, Job.id)
        .limit(_RETRYING_JOBS_SHOWN)
    ).all()
    return render(
        request,
        "status.html",
        show_nav=True,
        flash=[
            ("warning", message % {"state": state.text})
            for message, state in (
                (translations.gettext("arXiv is %(state)s"), arxiv),
                (translations.gettext("The model provider is %(state)s"), provider),
            )
            if state.unreachable
        ],
        paused_lines=paused_lines(session, translations),
        paused_jobs=session.scalar(select(func.count()).select_from(Job).where(Job.paused_reason.is_not(None))) or 0,
        announcements=_announcement_lines(session, datetime.now(UTC)),
        spent_usd=f"{micros_to_usd(committed_micros(session, today)):.2f}",
        budget_usd=f"{micros_to_usd(settings.daily_budget_micros):.2f}",
        arxiv=arxiv.text,
        provider=provider.text,
        needs_connection=(
            session.scalar(select(AIConnection.id).limit(1)) is None
            and provider.text == translations.gettext("unknown")
        ),
        next_run=next_run_line(settings, datetime.now(UTC)),
        late_runs=late_run_lines(session, translations),
        failed_jobs=failed_jobs,
        retrying_jobs=retrying_jobs,
        retry_time=lambda job: retry_time(job, settings),
        safe_job_error=lambda error: safe_job_error(error, translations),
    )
