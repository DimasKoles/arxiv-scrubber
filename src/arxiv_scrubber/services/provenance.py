"""Provenance of a paper's results: what judged and analysed it, from which text, when and at what cost."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    AnalysisRun,
    CallPaper,
    Judgement,
    PaperText,
    PaperVersion,
    SpendEntry,
    Verdict,
)

_PAPER_QUESTION_STAGE = "answer"
_ANALYSE_STAGE = "analyse"
_PRICED = "priced"


@dataclass(frozen=True)
class Cost:
    """Settled spend on one paper; a batched call adds an equal share of its cost per linked paper."""

    money_micros: int
    shared_micros: int
    batch_sizes: tuple[int, ...]
    quota_calls: int
    calls: int


@dataclass(frozen=True)
class Judged:
    """The judgement made last; ``model`` is None for a paper judged before models were recorded."""

    at: str
    model: str | None
    connection_label: str | None
    full_text_read: bool


@dataclass(frozen=True)
class Analysed:
    """One analysis run; ``cost`` is None when the run has no recorded calls."""

    at: str
    model: str
    connection_label: str | None
    text_source: str | None
    version: int
    cost: Cost | None


@dataclass(frozen=True)
class Provenance:
    judged: Judged | None
    analysed: Analysed | None
    analysis_unrecorded: bool
    earlier: tuple[Analysed, ...]
    cost: Cost


def provenance(session: Session, paper_id: int) -> Provenance:
    """Collect what is recorded about how the results on a paper page were made; read-only."""
    version_ids = {
        row.id: row.version
        for row in session.execute(
            select(PaperVersion.id, PaperVersion.version).where(PaperVersion.paper_id == paper_id)
        )
    }
    runs = session.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.paper_version_id.in_(version_ids))
        .order_by(AnalysisRun.created_at, AnalysisRun.id)
    ).all()
    entries = _entries(session, version_ids)
    analysed = [
        _analysed(session, run, version_ids[run.paper_version_id], _window(entries, runs, index))
        for index, run in enumerate(runs)
    ]
    has_verdicts = session.scalar(select(func.count()).where(Verdict.paper_version_id.in_(version_ids))) or 0
    return Provenance(
        judged=_judged(session, version_ids),
        analysed=analysed[-1] if analysed else None,
        analysis_unrecorded=not analysed and has_verdicts > 0,
        earlier=tuple(reversed(analysed[:-1])),
        cost=_cost(entries),
    )


def _judged(session: Session, version_ids: dict[int, int]) -> Judged | None:
    judgement = session.scalars(
        select(Judgement)
        .where(Judgement.paper_version_id.in_(version_ids))
        .order_by(Judgement.created_at.desc(), Judgement.paper_version_id.desc())
        .limit(1)
    ).first()
    if judgement is None:
        return None
    return Judged(judgement.created_at, judgement.model, judgement.connection_label, bool(judgement.full_text_read))


def _analysed(session: Session, run: AnalysisRun, version: int, entries: list[tuple[SpendEntry, int]]) -> Analysed:
    text_source = run.text_source
    if text_source is None and (stored := session.get(PaperText, run.paper_version_id)) is not None:
        text_source = stored.source
    return Analysed(
        at=run.created_at,
        model=run.model,
        connection_label=run.connection_label,
        text_source=text_source,
        version=version,
        cost=_cost(entries) if entries else None,
    )


def _entries(session: Session, version_ids: dict[int, int]) -> list[tuple[SpendEntry, int]]:
    """Settled calls linked to the paper, each with the number of papers it concerned; paper questions are left out."""
    links = select(CallPaper.spend_entry_id, func.count().label("papers")).group_by(CallPaper.spend_entry_id).subquery()
    mine = select(CallPaper.spend_entry_id).where(CallPaper.paper_version_id.in_(version_ids)).distinct()
    rows = session.execute(
        select(SpendEntry, links.c.papers)
        .join(links, links.c.spend_entry_id == SpendEntry.id)
        .where(
            SpendEntry.id.in_(mine),
            SpendEntry.status == "settled",
            SpendEntry.stage != _PAPER_QUESTION_STAGE,
        )
        .order_by(SpendEntry.created_at, SpendEntry.id)
    ).all()
    return [(entry, papers) for entry, papers in rows]


def _window(
    entries: list[tuple[SpendEntry, int]], runs: Sequence[AnalysisRun], index: int
) -> list[tuple[SpendEntry, int]]:
    """Analysis calls made from the start of this run to the start of the next one."""
    start = runs[index].created_at
    end = runs[index + 1].created_at if index + 1 < len(runs) else None
    return [
        (entry, papers)
        for entry, papers in entries
        if entry.stage == _ANALYSE_STAGE and entry.created_at >= start and (end is None or entry.created_at < end)
    ]


def _cost(entries: list[tuple[SpendEntry, int]]) -> Cost:
    money = shared = quota = 0
    sizes: list[int] = []
    for entry, papers in entries:
        if entry.cost_class != _PRICED:
            quota += 1
            continue
        share = _share(entry.actual_micros or 0, papers)
        money += share
        if papers > 1:
            shared += share
            sizes.append(papers)
    return Cost(money, shared, tuple(sorted(sizes)), quota, len(entries))


def _share(micros: int, papers: int) -> int:
    """An equal share of a call's cost, rounded to the nearest micro-dollar."""
    return (2 * micros + papers) // (2 * papers)
