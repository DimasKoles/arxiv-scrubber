"""Overview read model: the counting rules, counters, series, method groups and the overview card.

Every number is the length of its list: ``counters`` and ``papers_behind`` both run the query built by
``_rows`` for a counter key, so they cannot disagree (ADR-0031). A page that needs several numbers wraps its
reads in ``materialised`` so the screened-paper rows are evaluated once for the request.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import (
    ColumnElement,
    FromClause,
    ScalarSelect,
    Select,
    TableClause,
    and_,
    case,
    column,
    exists,
    func,
    insert,
    literal,
    select,
    table,
    text,
    true,
)
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Announcement,
    ArxivCategory,
    Claim,
    Feedback,
    Job,
    Paper,
    PaperVersion,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Review,
    RoleBinding,
    Screening,
    Setting,
    SpendEntry,
    Verdict,
)
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.overview import Counter, OverviewFilter
from arxiv_scrubber.i18n import month_bounds, researcher_today
from arxiv_scrubber.services.connections import LimitPause, limit_pauses
from arxiv_scrubber.services.review import connection_gap, onboarding_gap
from arxiv_scrubber.services.schedule import next_run_time

_CONSEQUENTIAL = ("supports", "contradicts", "extends")
_VERDICT_COUNTERS = {
    Counter.SUPPORTS,
    Counter.CONTRADICTS,
    Counter.EXTENDS,
    Counter.UNCLEAR,
    Counter.DISPUTED,
    Counter.OUT_OF_DATE,
    Counter.EARLIER_WORDING,
}
_DAY_FUNCTION = "overview_paper_day"
_BASE_TABLE = "overview_base"
_BASE_KEY = "overview_base_filters"
_BASE_COLUMNS = {
    "screening_id": "INTEGER",
    "paper_id": "INTEGER",
    "day": "TEXT",
    "version": "INTEGER",
    "score": "INTEGER",
    "topic_score": "INTEGER",
    "method_score": "INTEGER",
    "grp": "TEXT",
    "matched_method": "TEXT",
    "analysed": "INTEGER",
}
_NEWEST_RELATED = 5
_RECENT_PER_CLAIM = 5
_FINDING_COUNTERS = (Counter.SUPPORTS, Counter.CONTRADICTS, Counter.EXTENDS)
EMPTY_FIELD = "overview.empty.field"
EMPTY_CLAIMS = "overview.empty.claims"
EMPTY_METHODS = "overview.empty.methods"
NOT_RECORDED = "not_recorded"
FORMER_METHOD = "former"
NAMED_METHOD = "named"


@dataclass(frozen=True)
class Counters:
    """Every overview counter; the list behind a counter is addressed by the same ``Counter`` key."""

    own_papers: int
    related_all: int
    related_month: int
    related_otherwise_all: int
    related_otherwise_month: int
    screened: int
    deeply_analysed: int
    supports: int
    contradicts: int
    extends: int
    unclear: int
    disputed: int
    out_of_date: int
    earlier_wording: int


@dataclass(frozen=True)
class PaperRow:
    """One line of a list behind a counter: a paper, or a paper with one claim verdict."""

    paper_id: int | None
    arxiv_id: str
    title: str
    day: str | None
    group: str | None
    score: int | None
    topic_score: int | None
    method_score: int | None
    version: int | None
    matched_method: str | None = None
    reason: str | None = None
    verdict_id: int | None = None
    claim_id: int | None = None
    claim: str | None = None
    kind: str | None = None
    verdict_version: int | None = None
    quote: str | None = None


def counters(session: Session, *, today: date, filters: OverviewFilter | None = None) -> Counters:
    """Count every counter under the filters; ``today`` fixes the current calendar month.

    The screened-paper rows are read once for all their counters and the verdict rows once for all kinds, so the
    numbers still come from the rows the lists show.
    """
    filters = filters or OverviewFilter()
    zone = _zone(session)
    _register_day_function(session, zone)
    base = _screened(session, filters)
    in_month = and_(*_month(base, filters, today))
    direct, other = base.c.grp == "direct", base.c.grp == "other"

    def total(condition: ColumnElement[bool] | None = None) -> ColumnElement[int]:
        return func.coalesce(func.sum(case((condition, 1), else_=0) if condition is not None else 1), 0)

    screened = session.execute(
        select(
            total().label("screened"),
            total(direct).label("related_all"),
            total(and_(direct, in_month)).label("related_month"),
            total(other).label("related_otherwise_all"),
            total(and_(other, in_month)).label("related_otherwise_month"),
            total(base.c.analysed == 1).label("deeply_analysed"),
        ).select_from(base)
    ).one()
    verdicts = _verdict_rows(None, base, filters).subquery("verdicts")
    kinds = {
        row.kind: row.total
        for row in session.execute(select(verdicts.c.kind, func.count().label("total")).group_by(verdicts.c.kind))
    }
    own = session.scalar(select(func.count()).select_from(_own_paper_rows().subquery())) or 0
    values: dict[str, int] = {key.value: kinds.get(key.value, 0) for key in _VERDICT_COUNTERS}
    return Counters(own_papers=own, **dict(screened._mapping), **values)


def papers_behind(
    session: Session, key: Counter, filters: OverviewFilter | None = None, *, today: date | None = None
) -> list[PaperRow]:
    """List the papers (or verdicts) a counter counts, newest paper day first."""
    filters = filters or OverviewFilter()
    zone = _zone(session)
    if today is None:
        today = researcher_today(zone.key)
    _register_day_function(session, zone)
    rows = session.execute(_rows(key, filters, today, _screened(session, filters))).all()
    return [_paper_row(row) for row in rows]


def _zone(session: Session) -> ZoneInfo:
    name = session.scalar(select(Setting.time_zone).limit(1)) or "UTC"
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def _register_day_function(session: Session, zone: ZoneInfo) -> None:
    """Teach SQLite the paper day of a paper without announcements: its first submission in the zone."""

    @lru_cache(maxsize=4096)
    def local_day(submitted_at: str | None, created_at: str | None) -> str | None:
        for value in (submitted_at, created_at):
            if not value:
                continue
            try:
                moment = datetime.fromisoformat(value)
            except ValueError:
                continue
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=UTC)
            return moment.astimezone(zone).date().isoformat()
        return None

    connection = session.connection().connection.driver_connection
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("The overview needs a SQLite connection")
    connection.create_function(_DAY_FUNCTION, 2, local_day, deterministic=True)


def _paper_row(row: object) -> PaperRow:
    values = row._mapping  # type: ignore[attr-defined]
    return PaperRow(**{name: values[name] for name in PaperRow.__dataclass_fields__})


def _rows(key: Counter, filters: OverviewFilter, today: date, base: FromClause | None = None) -> Select[Any]:
    """The one query behind a counter and its list; ``base`` is the screened papers under ``filters``."""
    if key is Counter.OWN_PAPERS:
        return _own_paper_rows()
    if base is None:
        base = _screened_papers(filters).subquery("screened")
    if key in _VERDICT_COUNTERS:
        return _verdict_rows(key, base, filters)
    query = _paper_columns(base).select_from(_paper_source(base, reason=True))
    if key is Counter.RELATED_ALL:
        query = query.where(base.c.grp == "direct")
    elif key is Counter.RELATED_MONTH:
        query = query.where(base.c.grp == "direct", *_month(base, filters, today))
    elif key is Counter.RELATED_OTHERWISE_ALL:
        query = query.where(base.c.grp == "other")
    elif key is Counter.RELATED_OTHERWISE_MONTH:
        query = query.where(base.c.grp == "other", *_month(base, filters, today))
    elif key is Counter.DEEPLY_ANALYSED:
        query = query.where(base.c.analysed == 1)
    return query.order_by(base.c.day.desc(), base.c.score.desc(), base.c.paper_id)


def _month(base: FromClause, filters: OverviewFilter, today: date) -> list[ColumnElement[bool]]:
    """The current month, narrowed by the period filter."""
    first, last = month_bounds(today)
    start = max(first, filters.period_start) if filters.period_start else first
    end = min(last, filters.period_end) if filters.period_end else last
    return [base.c.day >= start.isoformat(), base.c.day <= end.isoformat()]


def _own_paper_rows() -> Select[Any]:
    """Own papers are a profile fact: the period, category and claim filters do not apply to them."""
    own = (
        select(Claim.source_ref.label("arxiv_id"))
        .where(Claim.source == "own_paper", Claim.source_ref.is_not(None), Claim.deleted_at.is_(None))
        .group_by(Claim.source_ref)
        .subquery("own")
    )
    day = func.coalesce(_first_announce_day(Paper.id), func.overview_paper_day(Paper.submitted_at, Paper.created_at))
    return (
        select(
            Paper.id.label("paper_id"),
            own.c.arxiv_id,
            func.coalesce(Paper.title, own.c.arxiv_id).label("title"),
            day.label("day"),
            *_no_screening_columns(Paper.latest_version),
        )
        .select_from(own.outerjoin(Paper, Paper.arxiv_id == own.c.arxiv_id))
        .order_by(own.c.arxiv_id)
    )


def _no_screening_columns(version: Any) -> list[Any]:
    return [
        literal(None).label("group"),
        literal(None).label("score"),
        literal(None).label("topic_score"),
        literal(None).label("method_score"),
        version.label("version"),
        literal(None).label("matched_method"),
        literal(None).label("reason"),
        literal(None).label("verdict_id"),
        literal(None).label("claim_id"),
        literal(None).label("claim"),
        literal(None).label("kind"),
        literal(None).label("verdict_version"),
        literal(None).label("quote"),
    ]


def _first_announce_day(paper_id: Any) -> ScalarSelect[str]:
    """The earliest announce day of an announcement the paper was screened in."""
    return (
        select(func.min(Announcement.announce_date))
        .join(Screening, Screening.announcement_id == Announcement.id)
        .where(Screening.paper_id == paper_id)
        .scalar_subquery()
    )


def _screened_papers(filters: OverviewFilter, *, include_text: bool = True) -> Select[Any]:
    """One row per screened paper: its latest screened version, group, scores and paper day."""
    rank = func.row_number().over(
        partition_by=Screening.paper_id, order_by=(Screening.paper_version.desc(), Screening.id.desc())
    )
    # "Analysed" is judged on the latest screened version only; verdicts of older versions show as out of date.
    analysed = func.max(case((Screening.status == "analysed", 1), else_=0)).over(
        partition_by=(Screening.paper_id, Screening.paper_version)
    )
    first_announced = (
        select(Screening.paper_id, func.min(Announcement.announce_date).label("day"))
        .join(Announcement, Announcement.id == Screening.announcement_id)
        .group_by(Screening.paper_id)
        .subquery("first_announced")
    )
    latest = (
        select(
            Screening.id.label("screening_id"),
            Screening.paper_id,
            Screening.paper_version.label("version"),
            Screening.score,
            Screening.topic_score,
            Screening.method_score,
            Screening.grp,
            Screening.matched_method,
            Screening.reason,
            rank.label("rank"),
            analysed.label("analysed"),
        )
        .where(Screening.score.is_not(None))
        .subquery("latest")
    )
    day = func.coalesce(first_announced.c.day, func.overview_paper_day(Paper.submitted_at, Paper.created_at))
    base_columns: list[Any] = [
        latest.c.screening_id,
        latest.c.paper_id,
        day.label("day"),
        latest.c.version,
        latest.c.score,
        latest.c.topic_score,
        latest.c.method_score,
        latest.c.grp,
        latest.c.matched_method,
        latest.c.analysed,
    ]
    if include_text:
        columns = [
            latest.c.screening_id,
            latest.c.paper_id,
            Paper.arxiv_id,
            Paper.title,
            Paper.categories,
            day.label("day"),
            latest.c.version,
            latest.c.score,
            latest.c.topic_score,
            latest.c.method_score,
            latest.c.grp,
            latest.c.matched_method,
            latest.c.reason,
            latest.c.analysed,
        ]
    else:
        columns = base_columns
    query = (
        select(*columns)
        .join(Paper, Paper.id == latest.c.paper_id)
        .outerjoin(first_announced, first_announced.c.paper_id == latest.c.paper_id)
        .where(latest.c.rank == 1)
    )
    if filters.category is not None:
        query = query.where(Paper.categories.like(f'%"{filters.category}"%'))
    outer = query.subquery("papers")
    bounded = select(outer)
    if filters.period_start is not None:
        bounded = bounded.where(outer.c.day >= filters.period_start.isoformat())
    if filters.period_end is not None:
        bounded = bounded.where(outer.c.day <= filters.period_end.isoformat())
    return bounded


def _base_table() -> TableClause:
    return table(_BASE_TABLE, *(column(name) for name in _BASE_COLUMNS))


def _is_materialised_base(base: FromClause) -> bool:
    return getattr(base, "name", None) == _BASE_TABLE


def _paper_source(base: FromClause, *, reason: bool = False) -> FromClause:
    """Add display-only paper fields after reading the compact materialised base."""
    if not _is_materialised_base(base):
        return base
    source = base.join(Paper, Paper.id == base.c.paper_id)
    return source.outerjoin(Screening, Screening.id == base.c.screening_id) if reason else source


def _display_columns(base: FromClause) -> tuple[Any, Any, Any]:
    """Return paper display fields whether they reside in the base or are joined on demand."""
    if _is_materialised_base(base):
        return Paper.arxiv_id, Paper.title, Screening.reason
    return base.c.arxiv_id, base.c.title, base.c.reason


def _screened(session: Session, filters: OverviewFilter) -> FromClause:
    """The screened papers under ``filters``: the request's materialised copy when it holds them, else the query."""
    if session.info.get(_BASE_KEY) == filters:
        return _base_table()
    return _screened_papers(filters).subquery("screened")


@contextmanager
def materialised(session: Session, filters: OverviewFilter | None = None) -> Iterator[None]:
    """Evaluate the screened papers under ``filters`` once; the overview reads in the block share the copy.

    The copy is a TEMP table of this connection, dropped on exit: nothing persists (ADR-0031). Reads under other
    filters, and nested blocks, fall back to their own query.
    """
    filters = filters or OverviewFilter()
    if _BASE_KEY in session.info:
        yield
        return
    _register_day_function(session, _zone(session))
    session.execute(text(f"DROP TABLE IF EXISTS temp.{_BASE_TABLE}"))
    definition = ", ".join(f"{name} {kind}" for name, kind in _BASE_COLUMNS.items())
    session.execute(text(f"CREATE TEMP TABLE {_BASE_TABLE} ({definition})"))
    session.execute(
        insert(_base_table()).from_select(list(_BASE_COLUMNS), _screened_papers(filters, include_text=False))
    )
    session.execute(text(f"CREATE INDEX temp.{_BASE_TABLE}_paper ON {_BASE_TABLE} (paper_id)"))
    session.info[_BASE_KEY] = filters
    try:
        yield
    finally:
        del session.info[_BASE_KEY]
        session.execute(text(f"DROP TABLE IF EXISTS temp.{_BASE_TABLE}"))


def _paper_columns(base: FromClause) -> Select[Any]:
    c = base.c
    arxiv_id, title, reason = _display_columns(base)
    return select(
        c.paper_id,
        arxiv_id,
        title,
        c.day,
        c.grp.label("group"),
        c.score,
        c.topic_score,
        c.method_score,
        c.version,
        c.matched_method,
        reason,
        literal(None).label("verdict_id"),
        literal(None).label("claim_id"),
        literal(None).label("claim"),
        literal(None).label("kind"),
        literal(None).label("verdict_version"),
        literal(None).label("quote"),
    )


def _verdict_rows(key: Counter | None, base: FromClause, filters: OverviewFilter) -> Select[Any]:
    """Per paper and claim, the one verdict that counts, labelled with the counter it falls under.

    ``key`` limits the rows to one counter; ``None`` keeps every kind.

    "Unrelated" is dropped after the ranking, so a current unrelated verdict still hides an older stale one.
    """
    rank = func.row_number().over(
        partition_by=(PaperVersion.paper_id, Verdict.claim_id),
        order_by=(Verdict.stale_reason.is_(None).desc(), PaperVersion.version.desc(), Verdict.id.desc()),
    )
    chosen = select(
        Verdict.id.label("verdict_id"),
        PaperVersion.paper_id,
        PaperVersion.version.label("verdict_version"),
        Verdict.claim_id,
        Verdict.verdict,
        Verdict.quote,
        Verdict.stale_reason,
        rank.label("rank"),
    ).join(PaperVersion, PaperVersion.id == Verdict.paper_version_id)
    chosen = chosen.join(Claim, Claim.id == Verdict.claim_id).where(Claim.deleted_at.is_(None))
    if filters.claim_id is not None:
        chosen = chosen.where(Verdict.claim_id == filters.claim_id)
    current = chosen.subquery("chosen")
    disputed = exists().where(Feedback.verdict_id == current.c.verdict_id, Feedback.mark == "disagree")
    has_quote = and_(current.c.quote.is_not(None), func.trim(current.c.quote) != "")
    kind = case(
        (current.c.stale_reason == "new_version", Counter.OUT_OF_DATE.value),
        (current.c.stale_reason == "claim_changed", Counter.EARLIER_WORDING.value),
        (disputed, Counter.DISPUTED.value),
        (and_(current.c.verdict.in_(_CONSEQUENTIAL), has_quote), current.c.verdict),
        else_=Counter.UNCLEAR.value,
    )
    c = base.c
    arxiv_id, title, reason = _display_columns(base)
    query = (
        select(
            c.paper_id,
            arxiv_id,
            title,
            c.day,
            c.grp.label("group"),
            c.score,
            c.topic_score,
            c.method_score,
            c.version,
            c.matched_method,
            reason,
            current.c.verdict_id,
            current.c.claim_id,
            Claim.text.label("claim"),
            kind.label("kind"),
            current.c.verdict_version,
            current.c.quote,
        )
        .select_from(_paper_source(base, reason=True))
        .join(current, and_(current.c.paper_id == c.paper_id, current.c.rank == 1))
        .join(Claim, Claim.id == current.c.claim_id)
        .where(current.c.verdict != "unrelated")
        .order_by(c.day.desc(), c.score.desc(), c.paper_id, current.c.claim_id)
    )
    return query if key is None else query.where(kind == key.value)


@dataclass(frozen=True)
class FieldPoint:
    """Papers screened on one paper day, in one category (``None`` for the day's total over distinct papers)."""

    day: str
    category: str | None
    screened: int
    direct: int
    other: int


@dataclass(frozen=True)
class CategoryTotal:
    category: str
    screened: int
    direct: int
    other: int


@dataclass(frozen=True)
class FieldSeries:
    """Per-day totals and per-day per-category numbers; ``empty_reason`` is set when no paper matches."""

    totals: tuple[FieldPoint, ...] = ()
    by_category: tuple[FieldPoint, ...] = ()
    top_categories: tuple[CategoryTotal, ...] = ()
    empty_reason: str | None = None


@dataclass(frozen=True)
class ClaimPoint:
    day: str
    supports: int
    contradicts: int
    extends: int


@dataclass(frozen=True)
class ClaimTrend:
    """How many papers support, contradict and extend one claim, per paper day, and the newest such papers."""

    claim_id: int
    claim: str
    supports: int
    contradicts: int
    extends: int
    days: tuple[ClaimPoint, ...]
    recent: tuple[PaperRow, ...]


@dataclass(frozen=True)
class ClaimSeries:
    claims: tuple[ClaimTrend, ...] = ()
    empty_reason: str | None = None


@dataclass(frozen=True)
class MethodGroup:
    """Related otherwise papers that matched one method; ``status`` is named, not_recorded or former."""

    method: str | None
    status: str
    papers: tuple[PaperRow, ...]


@dataclass(frozen=True)
class MethodGroups:
    groups: tuple[MethodGroup, ...] = ()
    empty_reason: str | None = None


def field_series(session: Session, filters: OverviewFilter | None = None) -> FieldSeries:
    """Screened, directly related and related otherwise papers per paper day and subscribed category.

    A paper listed in two categories counts in each category's numbers but once in the day totals.
    """
    filters = filters or OverviewFilter()
    _register_day_function(session, _zone(session))
    base = _screened(session, filters)
    counts = (
        func.count().label("screened"),
        func.coalesce(func.sum(case((base.c.grp == "direct", 1), else_=0)), 0).label("direct"),
        func.coalesce(func.sum(case((base.c.grp == "other", 1), else_=0)), 0).label("other"),
    )
    totals = [
        FieldPoint(row.day, None, row.screened, row.direct, row.other)
        for row in session.execute(select(base.c.day, *counts).group_by(base.c.day).order_by(base.c.day))
    ]
    if not totals:
        return FieldSeries(empty_reason=EMPTY_FIELD)
    source = _paper_source(base)
    categories = Paper.categories if _is_materialised_base(base) else base.c.categories
    listed = func.json_each(categories).table_valued("value")
    category: ColumnElement[bool] = listed.c.value.in_(_screened_categories(session))
    if filters.category is not None:
        category = and_(category, listed.c.value == filters.category)
    per_category = (
        select(base.c.day, listed.c.value.label("category"), *counts)
        .select_from(source.join(listed, true()))
        .where(category)
        .group_by(base.c.day, listed.c.value)
        .order_by(base.c.day, listed.c.value)
    )
    points = [
        FieldPoint(row.day, row.category, row.screened, row.direct, row.other) for row in session.execute(per_category)
    ]
    return FieldSeries(tuple(totals), tuple(points), _top_categories(points))


def claim_series(session: Session, filters: OverviewFilter | None = None, *, today: date | None = None) -> ClaimSeries:
    """Per live claim, the papers that support, contradict and extend it per paper day, and the newest of them."""
    filters = filters or OverviewFilter()
    _register_day_function(session, _zone(session))
    found: dict[int, list[PaperRow]] = defaultdict(list)
    kinds = {key.value for key in _FINDING_COUNTERS}
    for row in session.execute(_verdict_rows(None, _screened(session, filters), filters)):
        paper = _paper_row(row)
        if paper.kind in kinds:
            found[paper.claim_id or 0].append(paper)
    if not found:
        return ClaimSeries(empty_reason=EMPTY_CLAIMS)
    trends = []
    for claim_id, rows in found.items():
        by_day: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for paper in rows:
            by_day[paper.day or ""][paper.kind or ""] += 1
        days = tuple(
            ClaimPoint(day, kinds["supports"], kinds["contradicts"], kinds["extends"])
            for day, kinds in sorted(by_day.items())
        )
        newest = sorted(rows, key=lambda paper: (paper.day or "", paper.paper_id or 0), reverse=True)
        trends.append(
            ClaimTrend(
                claim_id,
                rows[0].claim or "",
                sum(point.supports for point in days),
                sum(point.contradicts for point in days),
                sum(point.extends for point in days),
                days,
                tuple(newest[:_RECENT_PER_CLAIM]),
            )
        )
    return ClaimSeries(tuple(sorted(trends, key=lambda trend: trend.claim_id)))


def method_groups(
    session: Session, filters: OverviewFilter | None = None, *, today: date | None = None
) -> MethodGroups:
    """Related otherwise papers grouped by the profile method they matched.

    Papers screened before the method was recorded form the "method not recorded" group; a stored method that
    is no longer in the profile forms a "former method" group.
    """
    filters = filters or OverviewFilter()
    zone = _zone(session)
    _register_day_function(session, zone)
    today = today or researcher_today(zone.key)
    rows = [
        _paper_row(row)
        for row in session.execute(_rows(Counter.RELATED_OTHERWISE_ALL, filters, today, _screened(session, filters)))
    ]
    if not rows:
        return MethodGroups(empty_reason=EMPTY_METHODS)
    current = {_fold(text) for text in session.scalars(select(ProfileTopic.text).where(ProfileTopic.kind == "method"))}
    grouped: dict[str | None, list[PaperRow]] = defaultdict(list)
    for paper in rows:
        method = (paper.matched_method or "").strip() or None
        grouped[method].append(paper)
    named = sorted(method for method in grouped if method is not None)
    groups = [
        MethodGroup(method, NAMED_METHOD if _fold(method) in current else FORMER_METHOD, tuple(grouped[method]))
        for method in named
    ]
    if None in grouped:
        groups.append(MethodGroup(None, NOT_RECORDED, tuple(grouped[None])))
    return MethodGroups(tuple(groups))


def _fold(text: str) -> str:
    return " ".join(text.split()).casefold()


def _screened_categories(session: Session) -> list[str]:
    """The categories the product screens: the subscribed and the method categories."""
    return sorted(
        set(session.scalars(select(ProfileCategory.category)))
        | set(session.scalars(select(ProfileMethodCategory.category)))
    )


def _top_categories(points: list[FieldPoint]) -> tuple[CategoryTotal, ...]:
    sums: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for point in points:
        total = sums[point.category or ""]
        total[0] += point.screened
        total[1] += point.direct
        total[2] += point.other
    ranked = sorted(sums.items(), key=lambda item: (-item[1][1], -item[1][0], item[0]))
    return tuple(CategoryTotal(category, *values) for category, values in ranked)


@dataclass(frozen=True)
class OnboardingStep:
    """One onboarding checklist step. ``status``: done, next, blocked or todo; ``blocked_by`` holds step keys."""

    number: int
    key: str
    status: str
    optional: bool = False
    blocked_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class OnboardingState:
    """The sad §4.5 predicate: review prerequisites hold, and an initial review or a ready digest exists."""

    prerequisites_gap: Message | None
    review_or_digest: bool
    profile_ready: bool = False
    connection_ready: bool = False
    has_claims: bool = False
    has_connections: bool = False
    connection_role: str | None = None
    connection_pause: LimitPause | None = None

    @property
    def finished(self) -> bool:
        return self.prerequisites_gap is None and self.review_or_digest

    @property
    def steps(self) -> tuple[OnboardingStep, ...]:
        """The four steps in order: profile, model connection, research claims (optional), initial review."""
        required_done = {"profile": self.profile_ready, "connection": self.connection_ready}
        nxt = next((key for key, done in required_done.items() if not done), None)
        steps = [
            OnboardingStep(1, "profile", "done" if self.profile_ready else "next" if nxt == "profile" else "todo"),
            OnboardingStep(
                2, "connection", "done" if self.connection_ready else "next" if nxt == "connection" else "todo"
            ),
            OnboardingStep(3, "claims", "done" if self.has_claims else "todo", optional=True),
        ]
        if self.review_or_digest:
            steps.append(OnboardingStep(4, "review", "done"))
        elif nxt is None:
            steps.append(OnboardingStep(4, "review", "next"))
        else:
            blockers = tuple(key for key, done in required_done.items() if not done)
            steps.append(OnboardingStep(4, "review", "blocked", blocked_by=blockers))
        return tuple(steps)


def onboarding_state(session: Session) -> OnboardingState:
    """Whether onboarding is finished and what each of its four steps looks like."""
    review = session.scalar(select(Review.id).limit(1)) is not None
    digest = session.scalar(select(Announcement.id).where(Announcement.status == "ready").limit(1)) is not None
    has_categories = session.scalar(select(ProfileCategory.category).limit(1)) is not None
    has_interest = (
        session.scalar(select(ProfileTopic.id).where(ProfileTopic.kind.in_(("topic", "method"))).limit(1)) is not None
    )
    has_claims = session.scalar(select(Claim.id).where(Claim.deleted_at.is_(None)).limit(1)) is not None
    gap = connection_gap(session)
    role = gap.params.get("role") if gap is not None else None
    role = role if isinstance(role, str) else None
    pause = next((pause for pause in limit_pauses(session) if pause.role == role), None)
    return OnboardingState(
        onboarding_gap(session),
        review or digest,
        profile_ready=has_categories and has_interest,
        connection_ready=gap is None,
        has_claims=has_claims,
        has_connections=session.scalar(select(AIConnection.id).limit(1)) is not None,
        connection_role=role,
        connection_pause=pause,
    )


@dataclass(frozen=True)
class NamedCode:
    code: str
    name: str


@dataclass(frozen=True)
class ProfileSummary:
    categories: tuple[NamedCode, ...]
    topics: tuple[str, ...]
    methods: tuple[str, ...]
    method_categories: tuple[NamedCode, ...]


@dataclass(frozen=True)
class ConnectionSummary:
    label: str
    kind: str
    status: str
    cost_class: str | None
    roles: tuple[RoleSummary, ...]


@dataclass(frozen=True)
class RoleSummary:
    """A model role bound to a connection and whether that role can run now."""

    role: str
    model: str
    status: str


@dataclass(frozen=True)
class ScheduleSummary:
    run_times: tuple[str, ...]
    time_zone: str
    next_run: datetime


@dataclass(frozen=True)
class SpendToday:
    """Today's ledger: money against the budget, or, when no connection costs money, the call count."""

    priced: bool
    spent_micros: int
    budget_micros: int
    calls: int


@dataclass(frozen=True)
class ClaimRef:
    claim_id: int
    text: str


@dataclass(frozen=True)
class Attention:
    failed_analyses: int
    paused_digest: str | None
    """The pause reason of a paused digest, or ``None``."""
    claims_without_verdict: tuple[ClaimRef, ...]
    """Live claims without any verdict yet."""

    @property
    def empty(self) -> bool:
        return not (self.failed_analyses or self.paused_digest or self.claims_without_verdict)


@dataclass(frozen=True)
class OverviewCard:
    onboarding: OnboardingState
    profile: ProfileSummary
    claims: int
    connections: tuple[ConnectionSummary, ...]
    schedule: ScheduleSummary | None
    latest_digest: str | None
    spend: SpendToday
    newest_related: tuple[PaperRow, ...]
    attention: Attention
    model_blockers: tuple[str, ...]
    stale_pause: bool


def overview_card(session: Session, *, now: datetime) -> OverviewCard:
    """Everything the overview card shows; ``now`` fixes today, the ledger day and the next run."""
    zone = _zone(session)
    today = researcher_today(zone.key, now)
    _register_day_function(session, zone)
    settings = session.get(Setting, 1)
    newest = session.execute(
        _rows(Counter.RELATED_ALL, OverviewFilter(), today, _screened(session, OverviewFilter())).limit(_NEWEST_RELATED)
    )
    attention = _attention(session)
    gap = connection_gap(session)
    blockers = {pause.role for pause in limit_pauses(session)}
    role = gap.params.get("role") if gap is not None else None
    if isinstance(role, str):
        blockers.add(role)
    return OverviewCard(
        onboarding=onboarding_state(session),
        profile=_profile_summary(session),
        claims=session.scalar(select(func.count()).select_from(Claim).where(Claim.deleted_at.is_(None))) or 0,
        connections=_connections(session),
        schedule=_schedule(settings, now),
        latest_digest=session.scalar(
            select(func.max(Announcement.announce_date)).where(Announcement.status == "ready")
        ),
        spend=_spend_today(session, settings, now),
        newest_related=tuple(_paper_row(row) for row in newest),
        attention=attention,
        model_blockers=tuple(sorted(blockers)),
        stale_pause=attention.paused_digest is not None and not blockers,
    )


@dataclass(frozen=True)
class FilterOptions:
    """The choices of the analytics filter form: subscribed categories and live claims."""

    categories: tuple[NamedCode, ...]
    claims: tuple[ClaimRef, ...]


def filter_options(session: Session) -> FilterOptions:
    claims = session.execute(select(Claim.id, Claim.text).where(Claim.deleted_at.is_(None)).order_by(Claim.id))
    return FilterOptions(
        _named(session, list(session.scalars(select(ProfileCategory.category)))),
        tuple(ClaimRef(claim_id, text) for claim_id, text in claims),
    )


def _named(session: Session, codes: list[str]) -> tuple[NamedCode, ...]:
    names = {
        code: name
        for code, name in session.execute(
            select(ArxivCategory.code, ArxivCategory.name).where(ArxivCategory.code.in_(codes))
        )
    }
    return tuple(NamedCode(code, names.get(code, code)) for code in sorted(codes))


def _profile_summary(session: Session) -> ProfileSummary:
    texts = session.execute(select(ProfileTopic.kind, ProfileTopic.text).order_by(ProfileTopic.id)).all()
    return ProfileSummary(
        categories=_named(session, list(session.scalars(select(ProfileCategory.category)))),
        topics=tuple(text for kind, text in texts if kind == "topic"),
        methods=tuple(text for kind, text in texts if kind == "method"),
        method_categories=_named(session, list(session.scalars(select(ProfileMethodCategory.category)))),
    )


def _connections(session: Session) -> tuple[ConnectionSummary, ...]:
    paused = {pause.role for pause in limit_pauses(session)}
    roles: dict[int, list[RoleSummary]] = defaultdict(list)
    for binding in session.scalars(select(RoleBinding).order_by(RoleBinding.role)):
        roles[binding.connection_id].append(
            RoleSummary(binding.role, binding.model, "waiting for limit" if binding.role in paused else "working")
        )
    return tuple(
        ConnectionSummary(row.label, row.kind, row.status, row.cost_class, tuple(roles[row.id]))
        for row in session.scalars(select(AIConnection).order_by(AIConnection.id))
    )


def _schedule(settings: Setting | None, now: datetime) -> ScheduleSummary | None:
    if settings is None:
        return None
    try:
        return ScheduleSummary(tuple(json.loads(settings.run_times)), settings.time_zone, next_run_time(settings, now))
    except (ValueError, ZoneInfoNotFoundError):
        return None


def _spend_today(session: Session, settings: Setting | None, now: datetime) -> SpendToday:
    day = now.astimezone(UTC).date().isoformat()
    priced = session.scalar(select(AIConnection.id).where(AIConnection.cost_class == "priced").limit(1)) is not None
    committed = case(
        (SpendEntry.status == "settled", SpendEntry.actual_micros),
        (SpendEntry.status == "reserved", SpendEntry.reserved_micros),
        else_=0,
    )
    spent = session.scalar(
        select(func.coalesce(func.sum(committed), 0)).where(
            SpendEntry.day == day, SpendEntry.cost_class == "priced", SpendEntry.review_id.is_(None)
        )
    )
    calls = session.scalar(
        select(func.count())
        .select_from(SpendEntry)
        .where(SpendEntry.day == day, SpendEntry.cost_class != "priced", SpendEntry.status != "released")
    )
    return SpendToday(priced, int(spent or 0), settings.daily_budget_micros if settings else 0, calls or 0)


def _attention(session: Session) -> Attention:
    failed = session.scalar(
        select(func.count(func.distinct(Screening.paper_id))).where(Screening.status == "analysis_failed")
    )
    paused = session.scalar(
        select(Job.paused_reason)
        .where(Job.type == "screen", Job.status == "queued", Job.paused_reason.is_not(None))
        .order_by(Job.next_run_at)
        .limit(1)
    )
    unjudged = (
        select(Claim.id, Claim.text)
        .where(Claim.deleted_at.is_(None), ~exists().where(Verdict.claim_id == Claim.id))
        .order_by(Claim.id)
    )
    return Attention(
        failed or 0, paused, tuple(ClaimRef(claim_id, text) for claim_id, text in session.execute(unjudged))
    )
