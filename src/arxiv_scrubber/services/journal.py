"""Activity journal: filtered rows of model calls, their cost sources and totals with money apart from quota."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from enum import StrEnum
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import Select, and_, case, exists, func, or_, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    Announcement,
    CallPaper,
    JobEvent,
    Paper,
    PaperVersion,
    Review,
    Search,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.domain.budget import micros_to_usd
from arxiv_scrubber.domain.errors import JournalInvalid
from arxiv_scrubber.domain.messages import Message

PAGE_SIZE = 50
_LOCAL_DAY_FUNCTION = "journal_local_day"
_FREE_CLASSES = ("free", "subscription")


class CostSource(StrEnum):
    """Where the amount shown on a journal row comes from; the web layer owns the wording."""

    REPORTED = "reported"
    ESTIMATE = "estimate"
    UNSOURCED = "unsourced"
    COUNTED_NOT_PRICED = "counted_not_priced"
    BILLED_ON_FREE_CONNECTION = "billed_on_free_connection"
    INTERRUPTED = "interrupted"
    NOT_BILLED = "not_billed"
    NOT_SETTLED = "not_settled"


@dataclass(frozen=True)
class JournalFilter:
    """The query-string filters of ``GET /journal``; dates are days in the researcher's time zone."""

    start: date
    end: date
    action_kind: str | None = None
    action_id: int | None = None
    model: str | None = None
    connection_id: int | None = None
    outcome: str | None = None
    paper_id: int | None = None
    legacy: bool = False


@dataclass(frozen=True)
class JournalPaper:
    paper_id: int
    arxiv_id: str
    title: str


@dataclass(frozen=True)
class JournalRow:
    id: int
    created_at: str
    action_id: int | None
    action_kind: str | None
    stage: str
    model: str
    connection_label: str | None
    attempt_kind: str | None
    provider_url: str | None
    duration_ms: int | None
    outcome: str | None
    provider_status: int | None
    composition: tuple[tuple[str, int, int], ...]
    input_tokens: int | None
    output_tokens: int | None
    cost_source: CostSource
    amount_micros: int | None
    papers: tuple[JournalPaper, ...]


@dataclass(frozen=True)
class JournalPage:
    rows: list[JournalRow]
    next_after: str | None


@dataclass
class Totals:
    """Money is summed over paid calls only; free and subscription calls are counted with their tokens."""

    calls: int = 0
    money_micros: int = 0
    money_calls: int = 0
    quota_calls: int = 0
    quota_input_tokens: int = 0
    quota_output_tokens: int = 0

    def add(self, other: Totals) -> None:
        self.calls += other.calls
        self.money_micros += other.money_micros
        self.money_calls += other.money_calls
        self.quota_calls += other.quota_calls
        self.quota_input_tokens += other.quota_input_tokens
        self.quota_output_tokens += other.quota_output_tokens


@dataclass(frozen=True)
class JournalTotals:
    """Totals of everything the filter matches; ``legacy`` rows are never part of ``by_action``."""

    total: Totals
    by_action: dict[str, Totals]
    by_model: dict[str, Totals]
    by_day: dict[str, Totals]
    legacy_by_stage: dict[str, Totals]


@dataclass(frozen=True)
class JournalObject:
    """What an action concerns; never a question's text or a draft's file name (AC-01)."""

    kind: str
    number: int | None = None
    text: str | None = None
    start: str | None = None
    end: str | None = None
    paper: JournalPaper | None = None


@dataclass(frozen=True)
class JournalEvent:
    id: int
    at: str
    action_kind: str
    job_type: str
    kind: str
    attempt: int | None


@dataclass(frozen=True)
class FormattedRow:
    """Display text of a row, shared by the page and the CSV export."""

    time: str
    amount: str | None
    row: JournalRow


def check_period(start: date, end: date, today: date) -> None:
    """Require a period that starts no later than it ends and is not wholly in the future."""
    if start > end:
        raise JournalInvalid(Message("journal.period_order"))
    if start > today:
        raise JournalInvalid(Message("journal.period_future"))


def format_cursor(row: JournalRow) -> str:
    return f"{row.created_at}.{row.id}"


def parse_cursor(value: str | None) -> tuple[str, int] | None:
    """Read ``<created_at>.<id>``; a malformed cursor means the first page."""
    created_at, _, row_id = (value or "").rpartition(".")
    return (created_at, int(row_id)) if created_at and row_id.isascii() and row_id.isdecimal() else None


def journal_page(
    session: Session, journal_filter: JournalFilter, after: str | None = None, *, page_size: int = PAGE_SIZE
) -> JournalPage:
    """One page of rows, newest first, keyset-paged on ``(created_at, id)``."""
    zone = journal_zone(session)
    statement = _base(journal_filter, zone)
    statement = statement.where(
        SpendEntry.action_id.is_(None) if journal_filter.legacy else SpendEntry.action_id.is_not(None)
    )
    cursor = parse_cursor(after)
    if cursor is not None:
        created_at, row_id = cursor
        statement = statement.where(
            or_(SpendEntry.created_at < created_at, and_(SpendEntry.created_at == created_at, SpendEntry.id < row_id))
        )
    found = session.execute(
        statement.order_by(SpendEntry.created_at.desc(), SpendEntry.id.desc()).limit(page_size + 1)
    ).all()
    papers = _papers(session, [entry.id for entry, *_ in found[:page_size]])
    rows = [
        _row(entry, kind, connection_class, papers.get(entry.id, ()))
        for entry, kind, connection_class in found[:page_size]
    ]
    return JournalPage(rows, format_cursor(rows[-1]) if len(found) > page_size else None)


def journal_totals(session: Session, journal_filter: JournalFilter) -> JournalTotals:
    """Totals by action kind, model and day, plus the legacy group by its original stage."""
    zone = journal_zone(session)
    _register_local_day(session, zone)
    entry = SpendEntry
    paid = and_(entry.status == "settled", entry.cost_class == "priced")
    counted = and_(entry.status == "settled", entry.cost_class.in_(_FREE_CLASSES))
    statement = (
        _base(journal_filter, zone)
        .with_only_columns(
            entry.action_id.is_(None),
            Action.kind,
            entry.stage,
            entry.model,
            func.journal_local_day(entry.created_at),
            func.count(),
            func.coalesce(func.sum(case((paid, entry.actual_micros), else_=0)), 0),
            func.coalesce(func.sum(case((paid, 1), else_=0)), 0),
            func.coalesce(func.sum(case((counted, 1), else_=0)), 0),
            func.coalesce(func.sum(case((counted, entry.input_tokens), else_=0)), 0),
            func.coalesce(func.sum(case((counted, entry.output_tokens), else_=0)), 0),
        )
        .group_by(
            entry.action_id.is_(None), Action.kind, entry.stage, entry.model, func.journal_local_day(entry.created_at)
        )
    )
    total = Totals()
    by_action: dict[str, Totals] = defaultdict(Totals)
    by_model: dict[str, Totals] = defaultdict(Totals)
    by_day: dict[str, Totals] = defaultdict(Totals)
    legacy: dict[str, Totals] = defaultdict(Totals)
    for is_legacy, kind, stage, model, day, *numbers in session.execute(statement):
        group = Totals(*(int(number) for number in numbers))
        total.add(group)
        by_model[model].add(group)
        by_day[day].add(group)
        if is_legacy:
            legacy[stage].add(group)
        else:
            by_action[kind].add(group)
    return JournalTotals(total, dict(by_action), dict(by_model), dict(sorted(by_day.items())), dict(legacy))


def format_row(row: JournalRow, zone: ZoneInfo) -> FormattedRow:
    """Time in the schedule's zone with the zone labelled, and the amount with its decimals."""
    amount = None if row.amount_micros is None else format_amount(row.amount_micros)
    return FormattedRow(format_time(row.created_at, zone), amount, row)


def format_time(value: str, zone: ZoneInfo) -> str:
    """A stored UTC time in the schedule's zone, the zone named."""
    moment = datetime.fromisoformat(value).astimezone(zone)
    return f"{moment:%Y-%m-%d %H:%M:%S} {moment.tzname()}"


def format_amount(micros: int) -> str:
    """USD with two decimals from one cent up; below one cent four decimals, more if four would round to zero."""
    amount = micros_to_usd(micros)
    if amount >= Decimal("0.01"):
        return f"{amount:.2f}"
    short = f"{amount:.4f}"
    return short if micros == 0 or Decimal(short) > 0 else f"{amount:.6f}"


def cost_source(entry: SpendEntry, connection_class: str | None) -> CostSource:
    """Classify a call from its own settled outcome."""
    if entry.status == "reserved":
        return CostSource.NOT_SETTLED
    if entry.status == "released":
        return CostSource.INTERRUPTED if entry.outcome == "interrupted" else CostSource.NOT_BILLED
    if entry.cost_class in _FREE_CLASSES:
        return CostSource.COUNTED_NOT_PRICED
    if connection_class == "free":
        return CostSource.BILLED_ON_FREE_CONNECTION
    if entry.cost_source == "reported":
        return CostSource.REPORTED
    if entry.cost_source == "estimate":
        return CostSource.ESTIMATE
    return CostSource.UNSOURCED


def _row(
    entry: SpendEntry, kind: str | None, connection_class: str | None, papers: tuple[JournalPaper, ...]
) -> JournalRow:
    source = cost_source(entry, connection_class)
    if source is CostSource.INTERRUPTED:
        amount = entry.reserved_micros if entry.cost_class == "priced" else None
    elif entry.status == "settled" and entry.cost_class == "priced":
        amount = entry.actual_micros
    else:
        amount = None
    return JournalRow(
        id=entry.id,
        created_at=entry.created_at,
        action_id=entry.action_id,
        action_kind=kind,
        stage=entry.stage,
        model=entry.model,
        connection_label=entry.connection_label,
        attempt_kind=entry.attempt_kind,
        provider_url=entry.provider_url,
        duration_ms=entry.duration_ms,
        outcome=entry.outcome,
        provider_status=entry.provider_status,
        composition=_composition(entry.composition),
        input_tokens=entry.input_tokens,
        output_tokens=entry.output_tokens,
        cost_source=source,
        amount_micros=amount,
        papers=papers,
    )


def _composition(value: str | None) -> tuple[tuple[str, int, int], ...]:
    try:
        return tuple((str(kind), int(count), int(chars)) for kind, count, chars in json.loads(value or "[]"))
    except (ValueError, TypeError):
        return ()


def _papers(session: Session, entry_ids: list[int]) -> dict[int, tuple[JournalPaper, ...]]:
    found: dict[int, set[JournalPaper]] = defaultdict(set)
    if entry_ids:
        statement = (
            select(CallPaper.spend_entry_id, Paper.id, Paper.arxiv_id, Paper.title)
            .join(PaperVersion, PaperVersion.id == CallPaper.paper_version_id)
            .join(Paper, Paper.id == PaperVersion.paper_id)
            .where(CallPaper.spend_entry_id.in_(entry_ids))
        )
        for entry_id, paper_id, arxiv_id, title in session.execute(statement):
            found[entry_id].add(JournalPaper(paper_id, arxiv_id, title))
    return {entry_id: tuple(sorted(papers, key=lambda paper: paper.paper_id)) for entry_id, papers in found.items()}


def _base(journal_filter: JournalFilter, zone: ZoneInfo) -> Select[Any, Any, Any]:
    """Ledger rows matching the filter, with the action kind and the connection's cost class."""
    start = datetime.combine(journal_filter.start, time.min, tzinfo=zone)
    end = datetime.combine(journal_filter.end + timedelta(days=1), time.min, tzinfo=zone)
    entry = SpendEntry
    statement = (
        select(entry, Action.kind, AIConnection.cost_class)
        .outerjoin(Action, Action.id == entry.action_id)
        .outerjoin(AIConnection, AIConnection.id == entry.connection_id)
    )
    statement = statement.where(entry.created_at >= _iso(start), entry.created_at < _iso(end))
    if journal_filter.action_kind is not None:
        statement = statement.where(Action.kind == journal_filter.action_kind)
    if journal_filter.action_id is not None:
        statement = statement.where(entry.action_id == journal_filter.action_id)
    if journal_filter.model is not None:
        statement = statement.where(entry.model == journal_filter.model)
    if journal_filter.connection_id is not None:
        statement = statement.where(entry.connection_id == journal_filter.connection_id)
    if journal_filter.outcome is not None:
        statement = statement.where(entry.outcome == journal_filter.outcome)
    if journal_filter.paper_id is not None:
        statement = statement.where(
            exists().where(
                CallPaper.spend_entry_id == entry.id,
                CallPaper.paper_version_id == PaperVersion.id,
                PaperVersion.paper_id == journal_filter.paper_id,
            )
        )
    return statement


def journal_zone(session: Session) -> ZoneInfo:
    name = session.scalar(select(Setting.time_zone).limit(1)) or "UTC"
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def _register_local_day(session: Session, zone: ZoneInfo) -> None:
    @lru_cache(maxsize=4096)
    def local_day(created_at: str) -> str:
        return datetime.fromisoformat(created_at).astimezone(zone).date().isoformat()

    connection = session.connection().connection.driver_connection
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("The journal needs a SQLite connection")
    connection.create_function(_LOCAL_DAY_FUNCTION, 1, local_day, deterministic=True)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def row_objects(session: Session, rows: list[JournalRow]) -> dict[int, JournalObject]:
    """The object of every action behind ``rows``, keyed by action id."""
    ids = {row.action_id for row in rows if row.action_id is not None}
    found: dict[int, JournalObject] = {}
    if not ids:
        return found
    for action in session.scalars(select(Action).where(Action.id.in_(ids))):
        found[action.id] = _object(session, action)
    return found


def _object(session: Session, action: Action) -> JournalObject:
    kind, number = action.object_kind, action.object_id
    if kind is None:
        return JournalObject("none")
    if kind == "question":
        return JournalObject(kind, text=action.started_at)
    if kind == "paper" and number is not None:
        paper = session.get(Paper, number)
        if paper is not None:
            return JournalObject(kind, number, paper=JournalPaper(paper.id, paper.arxiv_id, paper.title))
    if kind in ("review", "search") and number is not None:
        period = session.get(Review, number) if kind == "review" else session.get(Search, number)
        if period is not None:
            return JournalObject(kind, number, start=period.period_start, end=period.period_end)
    if kind == "connection" and number is not None:
        connection = session.get(AIConnection, number)
        if connection is not None:
            return JournalObject(kind, number, text=connection.label)
    if kind == "announcement" and number is not None:
        announcement = session.get(Announcement, number)
        if announcement is not None:
            return JournalObject(kind, number, text=announcement.announce_date)
    return JournalObject(kind, number)


def journal_events(session: Session, journal_filter: JournalFilter) -> list[JournalEvent]:
    """Job events of the period, newest first; filters that only concern model calls hide them."""
    if (
        journal_filter.legacy
        or journal_filter.model is not None
        or journal_filter.connection_id is not None
        or journal_filter.outcome is not None
        or journal_filter.paper_id is not None
    ):
        return []
    zone = journal_zone(session)
    start = datetime.combine(journal_filter.start, time.min, tzinfo=zone)
    end = datetime.combine(journal_filter.end + timedelta(days=1), time.min, tzinfo=zone)
    statement = (
        select(JobEvent, Action.kind)
        .join(Action, Action.id == JobEvent.action_id)
        .where(JobEvent.at >= _iso(start), JobEvent.at < _iso(end))
    )
    if journal_filter.action_kind is not None:
        statement = statement.where(Action.kind == journal_filter.action_kind)
    if journal_filter.action_id is not None:
        statement = statement.where(JobEvent.action_id == journal_filter.action_id)
    found = session.execute(statement.order_by(JobEvent.at.desc(), JobEvent.id.desc()).limit(PAGE_SIZE)).all()
    return [JournalEvent(event.id, event.at, kind, event.job_type, event.kind, event.attempt) for event, kind in found]


def model_options(session: Session, journal_filter: JournalFilter) -> list[str]:
    """Models called in the period, for the model filter."""
    zone = journal_zone(session)
    start = datetime.combine(journal_filter.start, time.min, tzinfo=zone)
    end = datetime.combine(journal_filter.end + timedelta(days=1), time.min, tzinfo=zone)
    statement = (
        select(SpendEntry.model)
        .where(SpendEntry.created_at >= _iso(start), SpendEntry.created_at < _iso(end))
        .distinct()
        .order_by(SpendEntry.model)
        .limit(200)
    )
    return list(session.scalars(statement))
