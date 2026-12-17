"""Status page: last announcements, digest delay, spend, reachability and failed jobs (SCR-12)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated
from zoneinfo import ZoneInfo

from babel.dates import format_datetime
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
    RoleBinding,
    Screening,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.domain.budget import micros_to_usd
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.schedule import expected_announce_date, is_announce_day, previous_announce_date
from arxiv_scrubber.services.budget import committed_micros, free_call_count
from arxiv_scrubber.services.connections import suggested_backup, switches_today
from arxiv_scrubber.services.review import uses_guarded_free_keys, uses_only_free_connections
from arxiv_scrubber.services.schedule import late_runs, next_run_time
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.estimates import next_run_estimate
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.settings import load_settings
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_PROVIDER_ERROR_PREFIX = "provider:"
_FAILED_JOBS_SHOWN = 50
_PAUSED_JOBS_SHOWN = 20
_RETRYING_JOBS_SHOWN = 50
_MISSING_MODEL_CONNECTION = re.compile(
    r"^The (?P<role>[a-z_]+) model role has no working connection\. Configure it on the Connections page\.$"
)


@dataclass(frozen=True)
class Reachability:
    text: str
    unreachable: bool = False


@dataclass(frozen=True)
class AnnouncementLine:
    category: str
    announce_date: str
    status: str
    delay: timedelta | None
    note: str | None = None
    restored: bool = False


@dataclass(frozen=True)
class PausedGroup:
    reason: str
    resumes_at: datetime | None
    waiting: list[str]


@dataclass(frozen=True)
class SwitchLine:
    role: str
    from_label: str
    to_label: str | None
    reason: str
    at: datetime
    resumes_at: datetime | None
    needs_sign_in: bool
    suggestion_id: int | None = None
    suggestion_label: str | None = None


@dataclass(frozen=True)
class ActiveJob:
    job: Job
    category: str | None
    announce_date: str | None
    papers: int | None
    elapsed: timedelta
    connection: str | None
    model: str | None
    spent_micros: int
    interrupted: bool


def safe_job_error(error: str | None, translations: Translations) -> str:
    """Return a fixed user-facing reason without exposing stored exception details."""
    if error in {"ArxivUnavailable", "arXiv unavailable"}:
        return translations.gettext("arXiv unavailable")
    if error in {"ProviderUnavailable", "provider unavailable"} or (error or "").startswith("provider:"):
        return translations.gettext("Provider unavailable")
    if error in {"ModelRoleUnavailable", "CliModelUnavailable", "model not available"}:
        return translations.gettext("Model not available")
    return translations.gettext("Stopped")


def format_delay(published_at: str | None, ready_at: str | None) -> timedelta | None:
    """Return the digest delay rounded down to a minute, or ``None`` when either time is unknown."""
    if not published_at or not ready_at:
        return None
    seconds = (
        datetime.strptime(ready_at, _TIME_FORMAT) - datetime.strptime(published_at, _TIME_FORMAT)
    ).total_seconds()
    minutes = max(0, int(seconds // 60))
    if minutes == 0:
        return None
    return timedelta(minutes=minutes)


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


def _announcement_note(value: str | None, translations: Translations) -> str | None:
    """Render persisted pause codes without exposing them as internal identifiers."""
    if value in {"digest.paused.limit_reached", "digest.paused.signed_out"}:
        return render_message(Message(value), translations)
    if value and _MISSING_MODEL_CONNECTION.fullmatch(value):
        return translations.gettext("The model for evaluating papers is not connected.")
    return value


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
        ) % {
            "count": count,
            "category": announcement.category,
            "date": announcement.announce_date,
        }
    paper = session.scalar(
        select(Paper)
        .join(PaperVersion, PaperVersion.paper_id == Paper.id)
        .join(Screening, Screening.paper_id == Paper.id)
        .where(PaperVersion.id == payload.get("paper_version_id"), Screening.id == payload.get("screening_id"))
    )
    return translations.gettext("one paper") if paper is None else f"{paper.arxiv_id} {paper.title}"


def paused_groups(session: Session, translations: Translations) -> list[PausedGroup]:
    """Group paused digest jobs by their recorded reason and resume time."""
    jobs = session.scalars(
        select(Job).where(Job.paused_reason.is_not(None)).order_by(Job.next_run_at, Job.id).limit(_PAUSED_JOBS_SHOWN)
    )
    grouped: dict[tuple[str, str], list[str]] = {}
    for job in jobs:
        reason = job.paused_reason or "signed_out"
        grouped.setdefault((reason, job.next_run_at), []).append(_waiting_papers(session, job, translations))
    return [
        PausedGroup(
            reason=reason,
            resumes_at=(
                None
                if reason == "model_unavailable"
                else datetime.strptime(resume_at, _TIME_FORMAT).replace(tzinfo=UTC)
            ),
            waiting=waiting,
        )
        for (reason, resume_at), waiting in grouped.items()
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


def next_run_line(settings: Setting, now: datetime, language: str) -> str:
    """Return the next run in the researcher's zone and interface language."""
    local = next_run_time(settings, now).astimezone(ZoneInfo(settings.time_zone))
    return format_datetime(local, format="EEE, d MMMM, HH:mm", locale=language)


def retry_time(job: Job, settings: Setting) -> str:
    """Format a review retry's scheduled time in the researcher's local time."""
    when = datetime.strptime(job.next_run_at, _TIME_FORMAT).replace(tzinfo=UTC)
    local = when.astimezone(ZoneInfo(settings.time_zone))
    return f"{local:%Y-%m-%d %H:%M} {settings.time_zone}"


def status_retry_time(job: Job, settings: Setting, language: str) -> str:
    """Format a status-page retry in local interface language and time."""
    when = datetime.strptime(job.next_run_at, _TIME_FORMAT).replace(tzinfo=UTC)
    local = when.astimezone(ZoneInfo(settings.time_zone))
    return format_datetime(local, format="EEE, d MMMM, HH:mm", locale=language)


def job_time(job: Job, settings: Setting, language: str = "en") -> str:
    """Format a completed or failed job's recorded moment in local interface time."""
    value = job.finished_at or job.created_at
    when = datetime.strptime(value, _TIME_FORMAT).replace(tzinfo=UTC)
    return format_datetime(when, format="EEE, d MMMM, HH:mm", tzinfo=ZoneInfo(settings.time_zone), locale=language)


def late_run_lines(session: Session, translations: Translations, settings: Setting, language: str) -> list[str]:
    """Describe each recent run that started more than five minutes after its run time."""
    lines: list[str] = []
    seen_slots: set[str] = set()
    for job in late_runs(session):
        if job.scheduled_for in seen_slots:
            continue
        seen_slots.add(job.scheduled_for or "")
        lines.append(
            translations.gettext("run due %(due)s started %(started)s")
            % {
                "due": format_datetime(
                    datetime.strptime(job.scheduled_for or "", _TIME_FORMAT).replace(tzinfo=UTC),
                    format="EEE, d MMMM, HH:mm",
                    tzinfo=ZoneInfo(settings.time_zone),
                    locale=language,
                ),
                "started": format_datetime(
                    datetime.strptime(job.locked_at or "", _TIME_FORMAT).replace(tzinfo=UTC),
                    format="EEE, d MMMM, HH:mm",
                    tzinfo=ZoneInfo(settings.time_zone),
                    locale=language,
                ),
            }
        )
    return lines


def active_jobs(session: Session, now: datetime, ledger_day: str) -> list[ActiveJob]:
    """List active work with only safe, researcher-facing progress details."""
    jobs = session.scalars(
        select(Job)
        .where(
            Job.status.in_(("queued", "running")),
            Job.paused_reason.is_(None),
            # A queued job whose time has not come waits for its schedule slot; it is not running.
            Job.next_run_at <= now.strftime(_TIME_FORMAT),
        )
        .order_by(Job.locked_at.is_(None), Job.locked_at, Job.id)
    )
    lines: list[ActiveJob] = []
    for job in jobs:
        try:
            payload = json.loads(job.payload)
        except json.JSONDecodeError:
            payload = {}
        announcement_id = payload.get("announcement_id") if isinstance(payload, dict) else None
        announcement = session.get(Announcement, announcement_id) if isinstance(announcement_id, int) else None
        papers = (
            session.scalar(
                select(func.count())
                .select_from(AnnouncementPaper)
                .where(AnnouncementPaper.announcement_id == announcement.id)
            )
            if announcement is not None
            else None
        )
        started = job.locked_at or job.created_at
        elapsed = max(now - datetime.strptime(started, _TIME_FORMAT).replace(tzinfo=UTC), timedelta())
        spend = session.scalar(
            select(
                func.coalesce(func.sum(func.coalesce(SpendEntry.actual_micros, SpendEntry.reserved_micros)), 0)
            ).where(SpendEntry.job_id == job.id, SpendEntry.day == ledger_day)
        )
        role = "judging" if job.type == "screen" else "reading" if job.type == "analyse_paper" else None
        binding = session.get(RoleBinding, role) if role else None
        connection = session.get(AIConnection, binding.connection_id) if binding else None
        last_progress = session.scalar(
            select(func.max(func.coalesce(SpendEntry.settled_at, SpendEntry.created_at))).where(
                SpendEntry.job_id == job.id
            )
        )
        quiet = now - datetime.strptime(max(started, last_progress or started), _TIME_FORMAT).replace(tzinfo=UTC)
        lines.append(
            ActiveJob(
                job=job,
                category=announcement.category if announcement else None,
                announce_date=announcement.announce_date if announcement else None,
                papers=papers,
                elapsed=elapsed,
                connection=connection.label if connection else None,
                model=binding.model if binding else None,
                spent_micros=int(spend or 0),
                interrupted=job.status == "running" and quiet > timedelta(minutes=10),
            )
        )
    return lines


def switch_lines(session: Session, today: str) -> list[SwitchLine]:
    """Resolve today's stored switch ids to the labels safe to show on the status page."""
    result: list[SwitchLine] = []
    for switch in switches_today(session, today):
        source = session.get(AIConnection, switch.from_connection_id)
        destination = session.get(AIConnection, switch.to_connection_id) if switch.to_connection_id else None
        if source is None:
            continue
        suggestion = suggested_backup(session, switch.role) if switch.to_connection_id is None else None
        result.append(
            SwitchLine(
                switch.role,
                source.label,
                destination.label if destination is not None else None,
                switch.reason,
                datetime.strptime(switch.at, _TIME_FORMAT).replace(tzinfo=UTC),
                (
                    datetime.strptime(source.unavailable_until, _TIME_FORMAT).replace(tzinfo=UTC)
                    if source.unavailable_until and not source.unavailable_until.startswith("9999-")
                    else None
                ),
                bool(source.unavailable_until and source.unavailable_until.startswith("9999-")),
                suggestion.id if suggestion is not None else None,
                suggestion.label if suggestion is not None else None,
            )
        )
    return result


@router.get("/status")
def status_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show what the system did: announcements, spend, reachability and dead-lettered jobs."""
    settings = load_settings(session)
    language = getattr(request.state, "lang", "en")
    now = datetime.now(UTC)
    ledger_today = now.date().isoformat()
    switches_today = now.astimezone(ZoneInfo(settings.time_zone)).date().isoformat()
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
        paused_groups=paused_groups(session, translations),
        paused_jobs=session.scalar(select(func.count()).select_from(Job).where(Job.paused_reason.is_not(None))) or 0,
        announcements=_announcement_lines(session, now),
        announcement_note=lambda note: _announcement_note(note, translations),
        spent_usd=micros_to_usd(committed_micros(session, ledger_today)),
        budget_usd=micros_to_usd(settings.daily_budget_micros),
        free_only=uses_only_free_connections(session),
        guarded_free=uses_guarded_free_keys(session),
        free_requests=free_call_count(session, ledger_today),
        arxiv=arxiv.text,
        provider=provider.text,
        needs_connection=(
            session.scalar(select(AIConnection.id).limit(1)) is None
            and provider.text == translations.gettext("unknown")
        ),
        next_run=next_run_line(settings, now, language),
        next_run_estimate=next_run_estimate(session, now),
        late_runs=late_run_lines(session, translations, settings, language),
        active_jobs=active_jobs(session, now, ledger_today),
        failed_jobs=failed_jobs,
        retrying_jobs=retrying_jobs,
        retry_time=lambda job: status_retry_time(job, settings, language),
        job_time=lambda job: job_time(job, settings, language),
        safe_job_error=lambda error: safe_job_error(error, translations),
        switches=switch_lines(session, switches_today),
        switch_time=lambda switch: format_datetime(
            switch.at, format="HH:mm z", tzinfo=ZoneInfo(settings.time_zone), locale=language
        ),
        switch_resume_time=lambda switch: format_datetime(
            switch.resumes_at, format="HH:mm z", tzinfo=ZoneInfo(settings.time_zone), locale=language
        ),
    )
