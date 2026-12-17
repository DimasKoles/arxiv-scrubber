"""Cost estimates shown next to every button that may spend money (ADR-0044).

An estimate never calls a provider and never writes a ledger row: money comes from the researcher's own recent
actions of the same kind, else from prices the LLM client has already cached times expected tokens per call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.client import cached_price
from arxiv_scrubber.adapters.llm.factory import binding_for
from arxiv_scrubber.adapters.llm.presets import PRESETS
from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    Announcement,
    AnnouncementPaper,
    RoleBackup,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.adapters.store.provider_prices import price as stored_price
from arxiv_scrubber.services.analyse import split_active
from arxiv_scrubber.services.budget import committed_micros, free_call_count
from arxiv_scrubber.services.judge import JUDGE_BATCH_SIZE

DEFAULT_JUDGE_MICROS = 400
DEFAULT_ANALYSE_MICROS = 10_000
ESTIMATE_LOW = 0.8
ESTIMATE_HIGH = 1.3
HISTORY_MIN_ACTIONS = 5
HISTORY_DAYS = 60
ANNOUNCEMENTS_AVERAGED = 7
_JUDGE_HISTORY = 200
_ANALYSE_HISTORY = 50
_ANALYSED_SHARE = 0.05
_LOW_PERCENTILE = 0.2
_HIGH_PERCENTILE = 0.8
_QUOTA_CLASSES = ("free", "subscription")

Source = Literal["history", "price_list"]
Budget = Literal["daily", "question_limit", "review_limit", "none"]


@dataclass(frozen=True)
class ModelUse:
    """One connection and model that will do part of the work, with the calls expected through it."""

    stage: str
    connection: str
    model: str
    cost_class: str | None
    calls: int
    backup: bool = False
    quota_left: int | None = None

    @property
    def counted(self) -> bool:
        """Whether the calls count against a quota instead of costing money."""
        return self.cost_class in _QUOTA_CLASSES


@dataclass(frozen=True)
class Estimate:
    """What an action is expected to do before it starts; ``None`` money means a price is not known yet."""

    kind: str
    units: int
    unit_name: str
    uses: tuple[ModelUse, ...]
    low_micros: int | None
    high_micros: int | None
    source: Source
    budget: Budget
    budget_left_micros: int | None
    shortfall: bool
    likely_done_share: float | None
    always_confirm: bool
    from_recent_announcements: bool = False


def needs_confirmation(estimate: Estimate, settings: Setting, budget_left: int | None = None) -> bool:
    """Whether a paid action must be explicitly confirmed before it starts."""
    if estimate.high_micros is None:
        return estimate.always_confirm
    if estimate.high_micros == 0:
        return False
    threshold = settings.confirm_threshold_micros
    if threshold is None:
        threshold = settings.daily_budget_micros // 4
    available = estimate.budget_left_micros if budget_left is None else budget_left
    return estimate.high_micros > threshold or (available is not None and estimate.high_micros > available)


@dataclass(frozen=True)
class _Step:
    stage: str
    calls_per_unit: float
    prompt_tokens: int
    completion_tokens: int
    split_only: bool = False


@dataclass(frozen=True)
class _Load:
    stage: str
    calls: float
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class _Plan:
    unit_name: str
    steps: tuple[_Step, ...]
    default_units: int | None = None


_SCREEN = _Step("screen", 1 / JUDGE_BATCH_SIZE, 4000, 1200)
_SCREEN_AND_ANALYSE = (
    _SCREEN,
    _Step("analyse", _ANALYSED_SHARE, 6000, 1500),
    _Step("extract", _ANALYSED_SHARE, 8000, 1000, split_only=True),
)
# Expected tokens per call are local assumptions: they only matter until the history path has five actions.
_PLANS: dict[str, _Plan] = {
    "analyse_now": _Plan(
        "papers", (_Step("analyse", 1, 6000, 1500), _Step("extract", 1, 8000, 1000, split_only=True)), 1
    ),
    "import": _Plan("identifiers", (_Step("extract", 1, 3000, 800),)),
    "draft_extraction": _Plan("drafts", (_Step("extract", 1, 12000, 2000),), 1),
    "run_now": _Plan("papers", _SCREEN_AND_ANALYSE),
    "digest_run": _Plan("papers", _SCREEN_AND_ANALYSE),
    "period_search": _Plan("papers", _SCREEN_AND_ANALYSE),
    "paper_question": _Plan("questions", (_Step("answer", 1, 8000, 1800),), 1),
    "initial_review": _Plan("papers", ()),
}


def estimate(
    session: Session,
    kind: str,
    *,
    now: datetime,
    units: int | None = None,
    judged: int | None = None,
    analyses: int | None = None,
) -> Estimate:
    """Estimate one action kind without any provider request or ledger write.

    ``units`` is what the button will process (papers, identifiers, questions, drafts); when omitted, one unit for
    single-object kinds and the mean of the last seven announcements for digest work. An initial review also takes
    the papers it will ``judged`` and ``analyses`` it will read, because cached judgements are left out.
    """
    plan = _PLANS.get(kind)
    if plan is None:
        raise ValueError(f"no estimate for action kind: {kind}")
    recent = False
    if units is None:
        units = plan.default_units
    if units is None:
        units, recent = recent_announcement_papers(session), True
    split = reading_is_split(session)
    if kind == "initial_review":
        if judged is None or analyses is None:
            raise ValueError("an initial review estimate needs judged and analyses")
        loads = _review_loads(judged, analyses, split)
    else:
        loads = [
            _Load(step.stage, step.calls_per_unit * units, step.prompt_tokens, step.completion_tokens)
            for step in plan.steps
            if split or not step.split_only
        ]
    uses = tuple(_uses(session, loads, now))
    backups = _paid_backups(session, loads)
    backup_micros, known = _backup_high(session, backups, now)
    if kind == "initial_review":
        low, high = _review_range(session, judged or 0, analyses or 0)
        source: Source = "history" if _has_review_history(session) else "price_list"
    else:
        history = _history_costs(session, kind, now)
        if len(history) >= HISTORY_MIN_ACTIONS:
            low = math.floor(_percentile(history, _LOW_PERCENTILE) * units)
            high = math.ceil(_percentile(history, _HIGH_PERCENTILE) * units)
            source = "history"
        else:
            expected, listed = _price_list_expected(session, loads, now)
            low, high, source = math.floor(ESTIMATE_LOW * expected), math.ceil(ESTIMATE_HIGH * expected), "price_list"
            known = known and listed
    high += backup_micros
    priced = any(not use.counted for use in uses)
    budget, left = _budget(session, kind, now, priced=priced)
    shortfall, share = _shortfall(left, low, high, uses)
    return Estimate(
        kind=kind,
        units=units,
        unit_name=plan.unit_name,
        uses=tuple(_group_uses(uses + _backup_uses(backups))),
        low_micros=low if known else None,
        high_micros=high if known else None,
        source=source,
        budget=budget,
        budget_left_micros=left,
        shortfall=shortfall,
        likely_done_share=share,
        always_confirm=priced and not known,
        from_recent_announcements=recent,
    )


def reading_is_split(session: Session) -> bool:
    """Whether paper analysis reads with a different model than it decides with."""
    _, reader = binding_for(session, "extract")
    _, decision = binding_for(session, "analyse")
    if reader is not None or decision is not None:
        return reader is not None and decision is not None and reader.model != decision.model
    settings = session.get(Setting, 1)
    return settings is not None and split_active(settings)


def recent_announcement_papers(session: Session) -> int:
    """The mean papers per announcement day over the last seven, rounded up; zero before any announcement."""
    counts = (
        select(Announcement.announce_date, func.count(func.distinct(AnnouncementPaper.paper_id)).label("papers"))
        .join(AnnouncementPaper, AnnouncementPaper.announcement_id == Announcement.id)
        .group_by(Announcement.announce_date)
        .order_by(Announcement.announce_date.desc())
        .limit(ANNOUNCEMENTS_AVERAGED)
        .subquery()
    )
    mean = session.scalar(select(func.avg(counts.c.papers)))
    return math.ceil(mean) if mean is not None else 0


def review_expected_micros(
    session: Session, judged: int, analyses: int, *, judge_priced: bool, reader_priced: bool, decision_priced: bool
) -> float:
    """The expected money of an initial review: ledger means per judged and analysed paper, else fixed defaults."""
    parts = 2 if reading_is_split(session) else 1
    priced_parts = int(decision_priced) + (int(reader_priced) if parts == 2 else 0)
    return (judged * _judge_micros(session) if judge_priced else 0) + analyses * _analyse_micros(
        session, priced_parts, parts
    )


def _review_loads(judged: int, analyses: int, split: bool) -> list[_Load]:
    """The calls of an initial review: judging per batch, then one analysis (and reading when split) per paper."""
    steps = {step.stage: step for step in _SCREEN_AND_ANALYSE}
    counts = {"screen": judged / JUDGE_BATCH_SIZE, "analyse": analyses, "extract": analyses if split else 0}
    return [
        _Load(stage, counts[stage], steps[stage].prompt_tokens, steps[stage].completion_tokens)
        for stage in ("screen", "analyse", "extract")
        if counts[stage]
    ]


def _review_range(session: Session, judged: int, analyses: int) -> tuple[int, int]:
    expected = review_expected_micros(
        session,
        judged,
        analyses,
        judge_priced=_is_priced(session, "screen"),
        reader_priced=_is_priced(session, "extract"),
        decision_priced=_is_priced(session, "analyse"),
    )
    return math.floor(ESTIMATE_LOW * expected), math.ceil(ESTIMATE_HIGH * expected)


def _has_review_history(session: Session) -> bool:
    return _mean_settled(session, "judge", 1) is not None or _mean_settled(session, "analyse", 1) is not None


def _judge_micros(session: Session) -> float:
    """The mean settled cost of one judged paper; ledger entries are per call of ``JUDGE_BATCH_SIZE`` papers."""
    mean = _mean_settled(session, "judge", _JUDGE_HISTORY)
    return DEFAULT_JUDGE_MICROS if mean is None else mean / JUDGE_BATCH_SIZE


def _analyse_micros(session: Session, priced_parts: int, parts: int) -> float:
    """The mean settled cost of one analysed paper; with the split each paper settles two entries.

    Only the parts of the analysis that go through priced connections cost money.
    """
    mean = _mean_settled(session, "analyse", parts * _ANALYSE_HISTORY)
    per_paper = DEFAULT_ANALYSE_MICROS if mean is None else mean * parts
    return per_paper * priced_parts / parts


def _mean_settled(session: Session, stage: str, last: int) -> float | None:
    costs = session.scalars(
        select(SpendEntry.actual_micros)
        .where(
            SpendEntry.stage == stage,
            SpendEntry.status == "settled",
            SpendEntry.actual_micros.is_not(None),
            SpendEntry.cost_class == "priced",
        )
        .order_by(SpendEntry.id.desc())
        .limit(last)
    ).all()
    return sum(costs) / len(costs) if costs else None  # type: ignore[arg-type]


def _chain(session: Session, stage: str) -> list[tuple[AIConnection, str, bool]]:
    """The working order of a stage's role: the primary, then backups, each with whether paid use is allowed."""
    role, binding = binding_for(session, stage)
    entries: list[tuple[int, str, bool]] = []
    if binding is not None:
        entries.append((binding.connection_id, binding.model, True))
    entries.extend(
        (backup.connection_id, backup.model, bool(backup.allow_paid))
        for backup in session.scalars(select(RoleBackup).where(RoleBackup.role == role).order_by(RoleBackup.position))
    )
    chain = []
    for connection_id, model, allow_paid in entries:
        connection = session.get(AIConnection, connection_id)
        if connection is not None:
            chain.append((connection, model, allow_paid))
    return chain


def _is_priced(session: Session, stage: str) -> bool:
    """Whether calls of a stage cost money; a stage without a connection or an unconfirmed one counts as priced."""
    chain = _chain(session, stage)
    return not chain or chain[0][0].cost_class in (None, "priced")


def _uses(session: Session, loads: list[_Load], now: datetime) -> list[ModelUse]:
    day = now.date().isoformat()
    uses = []
    for load in loads:
        chain = _chain(session, load.stage)
        connection, model = (chain[0][0], chain[0][1]) if chain else (None, "")
        uses.append(
            ModelUse(
                load.stage,
                connection.label if connection is not None else "",
                model,
                connection.cost_class if connection is not None else None,
                math.ceil(load.calls),
                quota_left=_quota_left(session, connection, day),
            )
        )
    return _group_uses(uses)


def _group_uses(uses: tuple[ModelUse, ...] | list[ModelUse]) -> list[ModelUse]:
    """Combine roles served by the same connection and model into one estimate line."""
    grouped: dict[tuple[str, str, str | None, int | None], ModelUse] = {}
    for use in uses:
        if not use.calls:
            continue
        key = (use.connection, use.model, use.cost_class, use.quota_left)
        old = grouped.get(key)
        grouped[key] = (
            use
            if old is None
            else ModelUse(
                use.stage,
                use.connection,
                use.model,
                use.cost_class,
                old.calls + use.calls,
                old.backup and use.backup,
                use.quota_left,
            )
        )
    return list(grouped.values())


def _quota_left(session: Session, connection: AIConnection | None, day: str) -> int | None:
    if connection is None or connection.cost_class != "free":
        return None
    preset = PRESETS.get(connection.preset)
    if preset is None or not preset.free_daily_requests:
        return None
    return max(0, preset.free_daily_requests - free_call_count(session, day, connection_id=connection.id))


def _paid_backups(session: Session, loads: list[_Load]) -> list[tuple[_Load, AIConnection, str]]:
    """The first paid backup of each load whose main connection is free or subscription."""
    result = []
    for load in loads:
        chain = _chain(session, load.stage)
        if not chain or chain[0][0].cost_class not in _QUOTA_CLASSES:
            continue
        for connection, model, allow_paid in chain[1:]:
            if allow_paid and connection.cost_class in (None, "priced"):
                result.append((load, connection, model))
                break
    return result


def _backup_uses(backups: list[tuple[_Load, AIConnection, str]]) -> tuple[ModelUse, ...]:
    return tuple(
        ModelUse(load.stage, connection.label, model, connection.cost_class, math.ceil(load.calls), backup=True)
        for load, connection, model in backups
        if math.ceil(load.calls)
    )


def _backup_high(session: Session, backups: list[tuple[_Load, AIConnection, str]], now: datetime) -> tuple[int, bool]:
    """The money a paid backup could add to the upper end, and whether every backup price is known."""
    total, known = 0, True
    for load, connection, model in backups:
        micros = _call_micros(session, connection, model, load, now)
        if micros is None:
            known = False
        else:
            total += math.ceil(ESTIMATE_HIGH * micros)
    return total, known


def _call_micros(
    session: Session, connection: AIConnection | None, model: str, load: _Load, now: datetime
) -> int | None:
    """The price-list money of a load through one connection, or ``None`` when no price is cached."""
    if connection is None:
        return None
    if connection.cost_class in _QUOTA_CLASSES:
        return 0
    preset = PRESETS.get(connection.preset)
    base_url = (preset.base_url if preset is not None else None) or connection.base_url
    price = cached_price(base_url, model, preset) if base_url else None
    if price is None and base_url and (preset is None or preset.price_source != "table"):
        price = stored_price(session, base_url, model, now=now)
    if price is None:
        return None
    per_call = load.prompt_tokens * price[0] + load.completion_tokens * price[1]
    return math.ceil(per_call * 1_000_000 * math.ceil(load.calls))


def _price_list_expected(session: Session, loads: list[_Load], now: datetime) -> tuple[int, bool]:
    total, known = 0, True
    for load in loads:
        chain = _chain(session, load.stage)
        micros = _call_micros(session, chain[0][0], chain[0][1], load, now) if chain else None
        if micros is None:
            known = False
        else:
            total += micros
    return total, known


def _history_costs(session: Session, kind: str, now: datetime) -> list[float]:
    """Cost per unit of recent finished actions whose every settled model is still bound to the kind's roles."""
    plan = _PLANS[kind]
    bound: set[str] = set()
    for step in plan.steps:
        role, binding = binding_for(session, step.stage)
        if binding is not None:
            bound.add(binding.model)
        bound.update(session.scalars(select(RoleBackup.model).where(RoleBackup.role == role)))
    cutoff = (now - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    actions = session.execute(
        select(Action.id, Action.unit_count).where(
            Action.kind == kind,
            Action.outcome == "finished",
            Action.unit_count > 0,
            Action.finished_at >= cutoff,
        )
    ).all()
    spend: dict[int, list[tuple[str, int, str]]] = {}
    ids = [action_id for action_id, _ in actions]
    for chunk in (ids[start : start + 500] for start in range(0, len(ids), 500)):
        for action_id, model, actual, cost_class in session.execute(
            select(SpendEntry.action_id, SpendEntry.model, SpendEntry.actual_micros, SpendEntry.cost_class).where(
                SpendEntry.action_id.in_(chunk), SpendEntry.status == "settled"
            )
        ):
            if action_id is not None:
                spend.setdefault(action_id, []).append((model, actual or 0, cost_class))
    costs = []
    for action_id, unit_count in actions:
        if not unit_count:
            continue
        entries = spend.get(action_id, [])
        if all(model in bound for model, _, _ in entries):
            costs.append(sum(actual for _, actual, cost_class in entries if cost_class == "priced") / unit_count)
    return costs


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _budget(session: Session, kind: str, now: datetime, *, priced: bool) -> tuple[Budget, int | None]:
    """The budget an action draws from and the money left in it."""
    if not priced:
        return "none", None
    if kind == "initial_review":
        return "review_limit", None
    settings = session.get(Setting, 1)
    if settings is None:
        return "daily", None
    day = now.date().isoformat()
    daily_left = max(0, settings.daily_budget_micros - committed_micros(session, day))
    if kind == "paper_question":
        question_left = max(0, settings.question_limit_micros - committed_micros(session, day, stage="answer"))
        return "question_limit", min(daily_left, question_left)
    return "daily", daily_left


def _shortfall(left: int | None, low: int, high: int, uses: tuple[ModelUse, ...]) -> tuple[bool, float | None]:
    """Whether the money or a free quota left is smaller than the upper end, and how much is likely to be done."""
    share = 1.0
    if left is not None and high > left:
        share = min(share, left / ((low + high) / 2))
    for use in uses:
        if use.quota_left is not None and use.calls > use.quota_left:
            share = min(share, use.quota_left / use.calls)
    short = (left is not None and high > left) or any(
        use.quota_left is not None and use.calls > use.quota_left for use in uses
    )
    return short, round(share, 2) if short else None
