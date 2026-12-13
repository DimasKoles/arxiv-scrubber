"""Estimate, run and rerun the initial review of a recent period."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv import ArxivSource, PaperMeta
from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, binding_for, model_for
from arxiv_scrubber.adapters.llm.presets import PRESETS
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Claim,
    Feedback,
    Judgement,
    Paper,
    PaperText,
    PaperVersion,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Review,
    RoleBinding,
    Screening,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.adapters.store.models import Verdict as VerdictRow
from arxiv_scrubber.adapters.store.vectors import all_vectors
from arxiv_scrubber.domain.errors import ReviewInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.quotes import quote_found
from arxiv_scrubber.domain.relevance import Group, Relation, needs_analysis, order_key, place
from arxiv_scrubber.domain.review import ReviewStatus, can_transition, validate_limit, validate_period
from arxiv_scrubber.domain.verdicts import Verdict
from arxiv_scrubber.services.analyse import (
    AnalysisUnavailable,
    analyse_paper,
    mark_analysis_failed,
    split_active,
    verdicts_reusable,
)
from arxiv_scrubber.services.budget import free_call_count
from arxiv_scrubber.services.judge import JUDGE_BATCH_SIZE, JudgeResult, judge, stored_judgement
from arxiv_scrubber.services.profile import fingerprint
from arxiv_scrubber.services.ranking import max_cosine
from arxiv_scrubber.services.screen import _paper_vectors
from arxiv_scrubber.services.search import _period_with_retries, _store_paper

_LOG = logging.getLogger("arxiv_scrubber")

PREFILTER_PER_CATEGORY = 300
JUDGE_CHUNK = 200
ANALYSE_CHUNK = 10
DEFAULT_JUDGE_MICROS = 400
DEFAULT_ANALYSE_MICROS = 10_000
_JUDGE_HISTORY = 200
_ANALYSE_HISTORY = 50
_ANALYSED_SHARE = 0.05
_ESTIMATE_LOW = 0.8
_ESTIMATE_HIGH = 1.3
_MICROS_PER_USD = 1_000_000
_MICROS_PER_CENT = 10_000
_ACTIVE = (ReviewStatus.ESTIMATING.value, ReviewStatus.AWAITING_CONFIRMATION.value, ReviewStatus.RUNNING.value)
_FINISHED = (ReviewStatus.DONE.value, ReviewStatus.LIMIT_REACHED.value)
WAITING_FOR_ARXIV = "Waiting for arXiv."
STOPPED = "The review stopped because of an error."


@dataclass(frozen=True)
class Highlight:
    """A reviewed paper whose analysis found a quoted passage that supports or contradicts a claim."""

    screening_id: int
    paper_id: int
    paper_title: str
    arxiv_id: str
    verdict_id: int
    verdict: Verdict
    claim_id: int
    claim_text: str
    quote: str
    explanation: str


@dataclass(frozen=True)
class CallEstimate:
    """Expected calls through one connection that has no per-call price, shown beside the money range."""

    work: str
    connection: str
    calls: int
    connection_id: int | None = None


@dataclass(frozen=True)
class FreeLimitWarning:
    """A free connection whose known daily request limit is smaller than the calls this review needs."""

    connection: str
    calls: int
    remaining: int


def start_estimate(session: Session, start: date, end: date, *, now: datetime) -> Review:
    """Validate the period and the onboarding state, create an estimating review and queue its estimate."""
    validate_period(start, end, now.astimezone(UTC).date())
    _require_onboarding(session)
    _refuse_while_active(session)
    review = Review(
        period_start=start.isoformat(),
        period_end=end.isoformat(),
        status=ReviewStatus.ESTIMATING.value,
        created_at=_iso(now),
    )
    session.add(review)
    session.flush()
    enqueue(
        session, "review_estimate", {"review_id": review.id}, idempotency_key=f"review_estimate:{review.id}", run_at=now
    )
    return review


def rerun(session: Session, review_id: int, *, now: datetime) -> Review:
    """Start a new review of the period of a finished one; the new list replaces the old one when it is done."""
    previous = _review(session, review_id)
    if previous.status not in _FINISHED:
        raise ReviewInvalid(Message("review.finished_only"))
    return start_estimate(
        session, date.fromisoformat(previous.period_start), date.fromisoformat(previous.period_end), now=now
    )


def run_estimate(session: Session, review_id: int, *, source: ArxivSource, now: datetime) -> None:
    """Count the period's papers per category and store the paper count and the cost range."""
    del now
    review = _review(session, review_id)
    if review.status != ReviewStatus.ESTIMATING.value:
        return
    start, end = date.fromisoformat(review.period_start), date.fromisoformat(review.period_end)
    subscribed, method = _categories(session)
    total = sum(source.count_period(category, start, end) for category in subscribed)
    total += sum(min(source.count_period(category, start, end), PREFILTER_PER_CATEGORY) for category in method)
    judged, analyses = _expected_work(session, review, total)
    judge_priced = _is_priced(session, "judge")
    reader_priced, decision_priced = _is_priced(session, "extract"), _is_priced(session, "analyse")
    parts = 2 if _split(session) else 1
    priced_parts = int(decision_priced) + (int(reader_priced) if parts == 2 else 0)
    expected = (judged * _judge_micros(session) if judge_priced else 0) + analyses * _analyse_micros(
        session, priced_parts, parts
    )
    review.estimate_papers = total
    review.estimate_low_micros = math.floor(_ESTIMATE_LOW * expected)
    review.estimate_high_micros = math.ceil(_ESTIMATE_HIGH * expected)
    review.last_error = None
    _move(review, ReviewStatus.AWAITING_CONFIRMATION)


def estimate_calls(session: Session, review: Review) -> list[CallEstimate]:
    """The expected number of calls for the roles bound to connections without a per-call price."""
    if review.estimate_papers is None:
        return []
    judged, analyses = _expected_work(session, review, review.estimate_papers)
    calls = []
    if not _is_priced(session, "judge"):
        calls.append(
            CallEstimate(
                "judging",
                _label(session, "judge"),
                math.ceil(judged / JUDGE_BATCH_SIZE),
                _connection_id(session, "judge"),
            )
        )
    stages = [("reading papers for analysis", "extract")] if _split(session) else []
    for work, stage in [("analysis", "analyse"), *stages]:
        if not _is_priced(session, stage):
            calls.append(CallEstimate(work, _label(session, stage), analyses, _connection_id(session, stage)))
    return [call for call in calls if call.calls]


def free_limit_warnings(session: Session, review: Review, *, day: str) -> list[FreeLimitWarning]:
    """Free connections whose known daily limit, less today's calls, is below the calls the review expects."""
    needed: dict[int, tuple[str, int]] = {}
    for call in estimate_calls(session, review):
        if call.connection_id is not None:
            label, total = needed.get(call.connection_id, (call.connection, 0))
            needed[call.connection_id] = (label, total + call.calls)
    warnings = []
    for connection_id, (label, calls) in needed.items():
        connection = session.get(AIConnection, connection_id)
        preset = PRESETS.get(connection.preset) if connection is not None else None
        if connection is None or connection.cost_class != "free" or preset is None or not preset.free_daily_requests:
            continue
        remaining = max(0, preset.free_daily_requests - free_call_count(session, day, connection_id=connection_id))
        if calls > remaining:
            warnings.append(FreeLimitWarning(label, calls, remaining))
    return warnings


def uses_only_free_connections(session: Session) -> bool:
    """Whether every connection the current review can call is confirmed free."""
    stages = ["screen", "analyse"]
    if _split(session):
        stages.append("extract")
    connections = [_bound_connection(session, stage) for stage in stages]
    return bool(connections) and all(
        connection is not None and connection.cost_class == "free" for connection in connections
    )


def uses_guarded_free_keys(session: Session) -> bool:
    """Whether every connection the review can call is free or a free-tier key counted as priced as a safety limit."""
    stages = ["screen", "analyse"]
    if _split(session):
        stages.append("extract")
    connections = [_bound_connection(session, stage) for stage in stages]
    return bool(connections) and all(
        connection is not None and (connection.cost_class == "free" or connection.preset == "gemini")
        for connection in connections
    )


def free_limit_usd(session: Session, review: Review) -> Decimal | None:
    """The safety cap set for a review that uses only free connections, else ``None``.

    It is twice the upper bound of the dollar estimate as if every call were priced (ADR-0019), at least one cent,
    rounded up to whole cents; it only matters if billing is enabled on a key that was free.
    """
    if review.estimate_papers is None or not uses_only_free_connections(session):
        return None
    judged, analyses = _expected_work(session, review, review.estimate_papers)
    parts = 2 if _split(session) else 1
    expected = judged * _judge_micros(session) + analyses * _analyse_micros(session, parts, parts)
    high_micros = math.ceil(_ESTIMATE_HIGH * expected)
    cents = max(1, math.ceil(2 * high_micros / _MICROS_PER_CENT))
    return Decimal(cents) / 100


def confirm(session: Session, review_id: int, limit_usd: Decimal | None, *, now: datetime) -> Review:
    """Store the one-off limit and the profile fingerprint, then queue the run.

    Without a typed limit a review that uses only free connections gets its safety cap.
    """
    review = _review(session, review_id)
    if review.status != ReviewStatus.AWAITING_CONFIRMATION.value:
        raise ReviewInvalid(Message("review.awaiting_confirmation"))
    if limit_usd is None:
        limit_usd = free_limit_usd(session, review)
    validate_limit(limit_usd)
    assert limit_usd is not None  # noqa: S101 - validate_limit rejects None
    _refuse_while_active(session, besides=review.id)
    review.limit_micros = int(limit_usd * _MICROS_PER_USD)
    review.profile_fingerprint = fingerprint(session)
    review.started_at = _iso(now)
    _move(review, ReviewStatus.RUNNING)
    subscribed, method = _categories(session)
    enqueue(
        session,
        "review_run",
        {"review_id": review.id, "categories": [*subscribed, *method], "step": 0},
        idempotency_key=f"review_run:{review.id}:0",
        run_at=now,
    )
    return review


def run_review(
    session: Session,
    review_id: int,
    categories: Sequence[str],
    step: int,
    *,
    source: ArxivSource,
    llm: Any,
    embedder: Any,
    now: datetime,
    job_id: int | None = None,
    last_attempt: bool = False,
) -> None:
    """Do one bounded step of a running review and queue the next one.

    A step lists one category, or judges up to ``JUDGE_CHUNK`` papers, or analyses up to ``ANALYSE_CHUNK`` papers.
    Progress lives in the screenings, so a restarted step repeats only work that is cached or not yet paid for.
    """
    review = _review(session, review_id)
    if review.status != ReviewStatus.RUNNING.value:
        return
    rest = list(categories)
    if rest:
        _list_category(session, review, rest.pop(0), source, embedder, now)
    elif _chunk(session, review, "ranked", JUDGE_CHUNK):
        _judge_chunk(session, review, source, llm, now, job_id)
    elif _analysable(session, review):
        _analyse_chunk(session, review, source, llm, now, job_id, last_attempt)
    else:
        limited = session.scalar(
            select(func.count())
            .select_from(Screening)
            .where(Screening.review_id == review.id, Screening.status.in_(("not_judged_limit", "not_analysed_limit")))
        )
        review.finished_at = _iso(now)
        _move(review, ReviewStatus.LIMIT_REACHED if limited else ReviewStatus.DONE)
        _LOG.info("review finished", extra={"job": job_id})
        return
    enqueue(
        session,
        "review_run",
        {"review_id": review.id, "categories": rest, "step": step + 1},
        idempotency_key=f"review_run:{review.id}:{step + 1}",
        run_at=now,
    )


def note_error(session: Session, review_id: int, message: str) -> None:
    """Show why a running review is waiting."""
    _review(session, review_id).last_error = message


def fail_review(session: Session, review_id: int, message: str, *, now: datetime) -> None:
    """Give up on a running or estimating review."""
    review = _review(session, review_id)
    review.last_error = message
    review.finished_at = _iso(now)
    review.status = ReviewStatus.FAILED.value


def limit_review(session: Session, review_id: int, *, now: datetime) -> None:
    """End a one-off review at a provider limit; judged papers keep their scores, the rest is marked unfinished."""
    review = _review(session, review_id)
    timestamp = _iso(now)
    for row in session.scalars(select(Screening).where(Screening.review_id == review.id, Screening.status == "ranked")):
        stored = stored_judgement(session, _version_id(session, row))
        if stored is not None and stored.relation is not None:
            _apply_judgement(row, stored, stored.relation)  # judged before the limit, only not yet placed
        else:
            row.status = "not_judged_limit"
        row.updated_at = timestamp
    claim_ids = list(session.scalars(select(Claim.id).where(Claim.deleted_at.is_(None))))
    for row in _analysable(session, review):
        if not verdicts_reusable(session, _version_id(session, row), claim_ids):
            row.status, row.updated_at = "not_analysed_limit", timestamp
    review.last_error, review.finished_at = "The model limit was reached.", timestamp
    _move(review, ReviewStatus.LIMIT_REACHED)


def highlights(session: Session, review_id: int) -> list[Highlight]:
    """List the analysed papers of a review that support or contradict a claim with a quote found in their text."""
    rows = session.execute(
        select(Screening, PaperVersion.id, Paper)
        .join(Paper, Paper.id == Screening.paper_id)
        .join(
            PaperVersion,
            (PaperVersion.paper_id == Screening.paper_id) & (PaperVersion.version == Screening.paper_version),
        )
        .where(
            Screening.review_id == review_id,
            Screening.status == "analysed",
            Screening.grp.in_((Group.DIRECT.value, Group.OTHER.value)),
        )
    ).all()
    claims = {claim.id: claim.text for claim in session.scalars(select(Claim).where(Claim.deleted_at.is_(None)))}
    found: list[tuple[Screening, Highlight]] = []
    for screening, version_id, paper in rows:
        latest: dict[int, VerdictRow] = {}
        for verdict in session.scalars(
            select(VerdictRow)
            .where(VerdictRow.paper_version_id == version_id, VerdictRow.stale_reason.is_(None))
            .order_by(VerdictRow.id)
        ):
            latest[verdict.claim_id] = verdict
        text = session.get(PaperText, version_id)
        for claim_id, verdict in sorted(latest.items()):
            if (
                claim_id in claims
                and verdict.verdict in (Verdict.SUPPORTS.value, Verdict.CONTRADICTS.value)
                and verdict.quote
                and text is not None
                and quote_found(verdict.quote, text.text)
            ):
                found.append(
                    (
                        screening,
                        Highlight(
                            screening.id,
                            screening.paper_id,
                            paper.title,
                            paper.arxiv_id,
                            verdict.id,
                            Verdict(verdict.verdict),
                            claim_id,
                            claims[claim_id],
                            verdict.quote,
                            verdict.explanation or "",
                        ),
                    )
                )
    found.sort(key=lambda item: (order_key(item[0].topic_score or 0, item[0].method_score or 0), item[0].id))
    return [highlight for _, highlight in found]


def onboarding_gap(session: Session) -> Message | None:
    """The first review prerequisite that does not hold, or ``None`` when a review could start."""
    try:
        _require_onboarding(session)
    except ReviewInvalid as error:
        return error.message
    return None


def connection_gap(session: Session) -> Message | None:
    """The model-connection prerequisite that does not hold, or ``None`` when the models are usable."""
    try:
        _require_connection(session)
    except ReviewInvalid as error:
        return error.message
    return None


def _require_onboarding(session: Session) -> None:
    _require_connection(session)
    has_interest = session.scalar(select(ProfileTopic.id).where(ProfileTopic.kind.in_(("topic", "method"))).limit(1))
    if has_interest is None:
        raise ReviewInvalid(Message("review.interest_required"))


def _require_connection(session: Session) -> None:
    settings = session.get(Setting, 1)
    has_roles = session.scalar(select(RoleBinding.role).limit(1)) is not None
    if has_roles or settings is None or (not settings.model_screen and not settings.model_analyse):
        try:
            model_for(session, "screen")
            model_for(session, "extract")
            model_for(session, "analyse")
        except ModelRoleUnavailable as error:
            raise ReviewInvalid(Message("model.role_unavailable", {"role": error.role})) from error
    elif not settings.provider_base_url or not settings.provider_api_key:
        raise ReviewInvalid(Message("review.provider_required"))
    elif not settings.model_screen or not settings.model_analyse:
        raise ReviewInvalid(Message("review.models_required"))


def _refuse_while_active(session: Session, besides: int | None = None) -> None:
    active = select(Review.id).where(Review.status.in_(_ACTIVE), Review.id != besides).limit(1)
    if session.scalar(active) is not None:
        raise ReviewInvalid(Message("review.active"))


def _review(session: Session, review_id: int) -> Review:
    review = session.get(Review, review_id)
    if review is None:
        raise ValueError("review not found")
    return review


def _move(review: Review, status: ReviewStatus) -> None:
    if not can_transition(ReviewStatus(review.status), status):
        raise ReviewInvalid(Message("review.transition_invalid"))
    review.status = status.value


def category_count(session: Session) -> int:
    """How many categories a review lists, for the progress of its first stage."""
    subscribed, method = _categories(session)
    return len(subscribed) + len(method)


def _categories(session: Session) -> tuple[list[str], list[str]]:
    """The subscribed categories and, when the profile has methods, the method categories."""
    subscribed = list(session.scalars(select(ProfileCategory.category).order_by(ProfileCategory.category)))
    has_methods = session.scalar(select(ProfileTopic.id).where(ProfileTopic.kind == "method").limit(1)) is not None
    method = (
        list(session.scalars(select(ProfileMethodCategory.category).order_by(ProfileMethodCategory.category)))
        if has_methods
        else []
    )
    return subscribed, method


def _cached(session: Session, review: Review, categories: set[str]) -> tuple[int, int]:
    """Count the period's papers already judged for this profile, and those of them still lacking verdicts.

    A cross-listed paper counts once per listed category, like the period's paper count it is subtracted from.
    """
    start, end = f"{review.period_start}T00:00:00Z", f"{review.period_end}T23:59:59Z"
    claim_ids = list(session.scalars(select(Claim.id).where(Claim.deleted_at.is_(None))))
    cached = extra = 0
    for judgement, paper in session.execute(
        select(Judgement, Paper)
        .join(PaperVersion, PaperVersion.id == Judgement.paper_version_id)
        .join(Paper, (Paper.id == PaperVersion.paper_id) & (Paper.latest_version == PaperVersion.version))
        .where(
            Judgement.profile_fingerprint == fingerprint(session),
            Paper.submitted_at >= start,
            Paper.submitted_at <= end,
        )
    ):
        if not categories.intersection(json.loads(paper.categories)):
            continue
        cached += len(categories.intersection(json.loads(paper.categories)))
        group = place(Relation(judgement.relation), judgement.topic_score, judgement.method_score)
        if needs_analysis(group) and not verdicts_reusable(session, judgement.paper_version_id, claim_ids):
            extra += 1
    return cached, extra


def _expected_work(session: Session, review: Review, total: int) -> tuple[int, int]:
    """The papers to judge and to analyse once the cached judgements are left out."""
    subscribed, method = _categories(session)
    cached, extra_analyses = _cached(session, review, set(subscribed) | set(method))
    judged = max(total - cached, 0)
    return judged, math.ceil(_ANALYSED_SHARE * judged) + extra_analyses


def _bound_connection(session: Session, stage: str) -> AIConnection | None:
    _, binding = binding_for(session, stage)
    return session.get(AIConnection, binding.connection_id) if binding is not None else None


def _is_priced(session: Session, stage: str) -> bool:
    """Whether calls of a stage cost money; a stage without a connection or an unconfirmed one counts as priced."""
    connection = _bound_connection(session, stage)
    return connection is None or connection.cost_class in (None, "priced")


def _connection_id(session: Session, stage: str) -> int | None:
    connection = _bound_connection(session, stage)
    return connection.id if connection is not None else None


def _label(session: Session, stage: str) -> str:
    connection = _bound_connection(session, stage)
    return connection.label if connection is not None else ""


def _split(session: Session) -> bool:
    _, reader = binding_for(session, "extract")
    _, decision = binding_for(session, "analyse")
    if reader is not None or decision is not None:
        return reader is not None and decision is not None and reader.model != decision.model
    settings = session.get(Setting, 1)
    return settings is not None and split_active(settings)


def _judge_micros(session: Session) -> float:
    """The mean settled cost of one judged paper; ledger entries are per call of ``JUDGE_BATCH_SIZE`` papers."""
    mean = _mean_settled(session, "judge", _JUDGE_HISTORY)
    return DEFAULT_JUDGE_MICROS if mean is None else mean / JUDGE_BATCH_SIZE


def _analyse_micros(session: Session, priced_parts: int, parts: int) -> float:
    """The mean settled cost of one analysed paper; with the split each paper settles two entries.

    Only the parts of the analysis that go through priced connections cost money.
    """
    history = parts * _ANALYSE_HISTORY
    mean = _mean_settled(session, "analyse", history)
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


def _list_category(
    session: Session, review: Review, category: str, source: ArxivSource, embedder: Any, now: datetime
) -> None:
    """Store a category's papers and screen them: all of a subscribed category, the best few of a method category."""
    start, end = date.fromisoformat(review.period_start), date.fromisoformat(review.period_end)
    stored: dict[int, PaperMeta] = {}
    for meta in _period_with_retries(source, category, start, end):
        stored[_store_paper(session, meta, now)] = meta
    papers = list(session.scalars(select(Paper).where(Paper.id.in_(stored)).order_by(Paper.id))) if stored else []
    vectors = _paper_vectors(session, embedder, [(paper, "new") for paper in papers])
    profile = all_vectors(session, "vec_profile_items")
    if session.get(ProfileMethodCategory, category) is None:
        similarity = {paper.id: max_cosine(vectors[paper.id], list(profile.values())) for paper in papers}
        kept = papers
    else:
        method_keys = [
            f"topic:{id_}" for id_ in session.scalars(select(ProfileTopic.id).where(ProfileTopic.kind == "method"))
        ]
        method_vectors = [profile[key] for key in method_keys if key in profile]
        similarity = {paper.id: max_cosine(vectors[paper.id], method_vectors) for paper in papers}
        kept = sorted(papers, key=lambda paper: (-similarity[paper.id], paper.id))[:PREFILTER_PER_CATEGORY]
    existing = set(session.scalars(select(Screening.paper_id).where(Screening.review_id == review.id)))
    timestamp = _iso(now)
    created = [
        Screening(
            paper_id=paper.id,
            review_id=review.id,
            paper_version=paper.latest_version,
            rank_similarity=similarity[paper.id],
            status="ranked",
            created_at=timestamp,
            updated_at=timestamp,
        )
        for paper in kept
        if paper.id not in existing
    ]
    session.add_all(created)
    session.flush()
    _copy_feedback(session, review, created)


def _copy_feedback(session: Session, review: Review, created: list[Screening]) -> None:
    """Carry the marks given on the previous finished review's screenings of the same paper versions over."""
    previous = session.scalar(
        select(Review.id).where(Review.id < review.id, Review.status.in_(_FINISHED)).order_by(Review.id.desc()).limit(1)
    )
    if previous is None or not created:
        return
    marks = session.execute(
        select(Feedback, Screening.paper_version)
        .join(Screening, Screening.id == Feedback.screening_id)
        .where(Screening.review_id == previous, Feedback.paper_id.in_([s.paper_id for s in created]))
        .order_by(Feedback.id)
    ).all()
    by_version: dict[tuple[int, int], list[Feedback]] = {}
    for mark, version in marks:
        by_version.setdefault((mark.paper_id, version), []).append(mark)
    for screening in created:
        for mark in by_version.get((screening.paper_id, screening.paper_version), []):
            session.add(
                Feedback(
                    screening_id=screening.id,
                    verdict_id=mark.verdict_id,
                    paper_id=mark.paper_id,
                    mark=mark.mark,
                    created_at=mark.created_at,
                )
            )
    session.flush()


def _chunk(session: Session, review: Review, status: str, size: int) -> list[Screening]:
    return list(
        session.scalars(
            select(Screening)
            .where(Screening.review_id == review.id, Screening.status == status)
            .order_by(Screening.id)
            .limit(size)
        )
    )


def _judge_chunk(session: Session, review: Review, source: Any, llm: Any, now: datetime, job_id: int | None) -> None:
    settings = _settings(session)
    selected = model_for(session, "screen") if llm is None else None
    llm = selected.llm if selected is not None else llm
    model = selected.model if selected is not None else settings.model_screen or ""
    rows = _chunk(session, review, "ranked", JUDGE_CHUNK)
    papers = [session.get(Paper, row.paper_id) for row in rows]
    timestamp = _iso(now)

    def settle(done: dict[int, JudgeResult]) -> None:
        """Move the rows judged so far out of ``ranked`` so a poll between batches sees them."""
        for row in rows:
            result = done.get(_version_id(session, row))
            if row.status == "ranked" and result is not None and result.status != "not_judged_limit":
                row.updated_at = timestamp
                _apply_result(row, result)
        session.commit()

    results = judge(
        session,
        llm,
        [paper for paper in papers if paper is not None],
        model=model,
        review_id=review.id,
        job_id=job_id,
        now=now,
        full_text=source.fetch_full_text,
        connection_id=selected.connection.id if selected is not None else None,
        cost_class=(selected.connection.cost_class if selected is not None else None) or "priced",
        on_batch=settle,
    )
    limit_reached = False
    for row, result in zip(rows, results, strict=True):
        if row.status != "ranked":
            continue
        row.updated_at = timestamp
        if result.status == "not_judged_limit":
            row.status, limit_reached = "not_judged_limit", True
        else:
            _apply_result(row, result)
    if limit_reached:
        fingerprint_now = fingerprint(session)
        for row in _chunk(session, review, "ranked", 1_000_000):
            if session.get(Judgement, (_version_id(session, row), fingerprint_now)) is None:
                row.status, row.updated_at = "not_judged_limit", timestamp
    session.commit()


def _apply_result(row: Screening, result: JudgeResult) -> None:
    if result.status == "judged" and result.relation is not None:
        _apply_judgement(row, result, result.relation)
    else:
        row.status = "judge_failed"


def _apply_judgement(row: Screening, result: JudgeResult, relation: Relation) -> None:
    """Store a finished judgement on its screening and place the paper in its group."""
    row.topic_score, row.method_score = result.topic_score, result.method_score
    row.score = max(result.topic_score, result.method_score)
    row.relation, row.reason, row.full_text_read = relation.value, result.reason, int(result.full_text_read)
    row.matched_method = result.matched_method
    row.grp = place(relation, result.topic_score, result.method_score).value
    row.status = "scored"


def _analysable(session: Session, review: Review) -> list[Screening]:
    rows = session.scalars(
        select(Screening).where(
            Screening.review_id == review.id,
            Screening.status.in_(("scored", "analysis_queued")),
            Screening.grp.in_((Group.DIRECT.value, Group.OTHER.value)),
        )
    )
    return sorted(rows, key=lambda row: (order_key(row.topic_score or 0, row.method_score or 0), row.id))


def _analyse_chunk(
    session: Session,
    review: Review,
    source: Any,
    llm: Any,
    now: datetime,
    job_id: int | None,
    last_attempt: bool,
) -> None:
    pending = _analysable(session, review)
    for index, row in enumerate(pending[:ANALYSE_CHUNK]):
        version_id = _version_id(session, row)
        try:
            analyse_paper(
                session,
                version_id,
                screening_id=row.id,
                arxiv=source,
                llm=llm,
                now=now,
                job_id=job_id,
                review_id=review.id,
            )
        except AnalysisUnavailable as error:
            paper = session.get(Paper, row.paper_id)
            _LOG.warning(
                "review paper analysis failed"
                if last_attempt or not error.retryable
                else "review paper analysis postponed",
                extra={"arxiv_id": paper.arxiv_id if paper is not None else None, "reason": str(error)},
            )
            if error.retryable and not last_attempt:
                row.status, row.updated_at = "analysis_queued", _iso(now)
                session.commit()
                raise
            if error.pause_reason is not None:
                review.last_error = str(error)
                row.status, row.updated_at = "not_analysed_limit", _iso(now)
            else:
                mark_analysis_failed(session, row.id, now, error.failure)
        session.commit()
        if row.status == "not_analysed_limit":
            claim_ids = list(session.scalars(select(Claim.id).where(Claim.deleted_at.is_(None))))
            for rest in pending[index + 1 :]:
                if not verdicts_reusable(session, _version_id(session, rest), claim_ids):
                    rest.status, rest.updated_at = "not_analysed_limit", _iso(now)
            session.commit()
            return


def _version_id(session: Session, row: Screening) -> int:
    version_id = session.scalar(
        select(PaperVersion.id).where(PaperVersion.paper_id == row.paper_id, PaperVersion.version == row.paper_version)
    )
    if version_id is None:
        raise ValueError("paper version not found")
    return version_id


def _settings(session: Session) -> Setting:
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")
    return settings


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
