"""Deep-analyse a paper against the researcher's claims and store evidence-checked verdicts."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, ClassVar

from pydantic import BaseModel, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable
from arxiv_scrubber.adapters.llm.client import (
    LimitReached,
    ModelOutputInvalid,
    PriceUnknown,
    ProviderUnavailable,
    SignInExpired,
)
from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, ModelSelection, model_for
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    AnalysisRun,
    Claim,
    Paper,
    PaperText,
    PaperVersion,
    Screening,
    Setting,
)
from arxiv_scrubber.adapters.store.models import Verdict as VerdictRow
from arxiv_scrubber.domain.composition import Composition, CompositionKind
from arxiv_scrubber.domain.verdicts import Verdict, enforce_evidence
from arxiv_scrubber.services.actions import current_action
from arxiv_scrubber.services.budget import BudgetReached, paid_call
from arxiv_scrubber.services.prompts import (
    ANALYSE_REVIEW_SYSTEM,
    ANALYSE_SYSTEM,
    DECIDE_REVIEW_SYSTEM,
    DECIDE_SYSTEM,
    EVIDENCE_SYSTEM,
    analyse_user,
    decide_user,
    explanation_language,
    in_language,
    truncate_analysis_text,
)

_LOG = logging.getLogger("arxiv_scrubber")
_MAX_TOKENS = 2000
_REVIEW_MAX_TOKENS = 3000
_EVIDENCE_MAX_TOKENS = 4000
_MAX_PASSAGES = 8
_MAX_PASSAGE_CHARS = 400
_MAX_SUMMARY_CHARS = 300


class AnalysisUnavailable(Exception):
    """Analysis cannot continue, optionally because a later retry may fix it.

    ``failure`` is the category stored on the screening when the analysis gives up.
    """

    def __init__(
        self,
        reason: str,
        *,
        retryable: bool = True,
        pause_reason: str | None = None,
        failure: str = "other",
    ) -> None:
        super().__init__(reason)
        self.retryable = retryable
        self.pause_reason = pause_reason
        self.failure = failure


@dataclass(frozen=True)
class ReplyRejected:
    """The model's reply did not match the schema; ``reason`` is the ``ModelOutputInvalid`` code."""

    reason: str


class ClaimVerdict(BaseModel):
    claim_id: int
    verdict: Verdict
    quote: str | None = None
    explanation: str = ""

    _EXPLANATION_LIMIT: ClassVar[int] = 400

    @field_validator("verdict", mode="before")
    @classmethod
    def _tolerate_verdict_case(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("explanation", mode="before")
    @classmethod
    def _clip_explanation(cls, value: object) -> object:
        """A too long or missing explanation is a harmless flaw, not a reason to discard every verdict."""
        if value is None:
            return ""
        return value[: cls._EXPLANATION_LIMIT] if isinstance(value, str) else value


class AnalysisReply(BaseModel):
    """The fixed schema of a paid analysis reply."""

    verdicts: list[ClaimVerdict]


class ReviewClaimVerdict(ClaimVerdict):
    _EXPLANATION_LIMIT: ClassVar[int] = 800


class ReviewAnalysisReply(AnalysisReply):
    """The fixed schema of a paid review analysis reply, whose explanations may be longer."""

    verdicts: list[ReviewClaimVerdict]  # type: ignore[assignment]


class EvidenceSummary(BaseModel):
    claim_id: int
    summary: str


class EvidenceReply(BaseModel):
    """The fixed schema of the reader's reply: verbatim passages and a summary per claim."""

    passages: list[str]
    claims: list[EvidenceSummary]


def decision_request(claims: list[tuple[int, str]], title: str, abstract: str, evidence: EvidenceReply) -> str:
    """Build the decision request from the reader's reply, bounding the passages and summaries it carries."""
    passages = [passage[:_MAX_PASSAGE_CHARS] for passage in evidence.passages[:_MAX_PASSAGES]]
    summaries: dict[int, str] = {}
    for item in evidence.claims:
        summaries.setdefault(item.claim_id, item.summary[:_MAX_SUMMARY_CHARS])
    return decide_user(claims, title, abstract, passages, summaries)


def split_active(settings: Setting) -> bool:
    """Whether a cheap reader model prepares the evidence for the analysis model."""
    return bool(settings.model_extract) and settings.model_extract != settings.model_analyse


def analyse_paper(
    session: Session,
    paper_version_id: int,
    *,
    screening_id: int | None,
    arxiv: Any,
    llm: Any,
    now: datetime,
    job_id: int | None = None,
    review_id: int | None = None,
) -> None:
    """Store one verdict per claim for the latest version of a paper and update its screening.

    With ``review_id`` the call spends from that review's limit, asks for the longer review explanation, and reuses
    the current verdicts of the paper version without paying when every claim already has one.

    Raises ``AnalysisUnavailable`` when the full text or the model cannot be reached; the caller retries.
    """
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")
    screening = session.get(Screening, screening_id) if screening_id is not None else None
    timestamp = _iso(now)

    version = _latest_version(session, paper_version_id)
    claims = [
        (claim.id, claim.text)
        for claim in session.scalars(select(Claim).where(Claim.deleted_at.is_(None)).order_by(Claim.id))
    ]
    if claims and review_id is not None and verdicts_reusable(session, version.id, [id_ for id_, _ in claims]):
        _set_status(screening, "analysed", timestamp)
        return
    if claims:
        try:
            decision = model_for(session, "analyse") if llm is None else None
            reader = model_for(session, "extract") if llm is None else None
        except ModelRoleUnavailable as error:
            raise AnalysisUnavailable(str(error), retryable=False, pause_reason="model_unavailable") from error
        llm = decision.llm if decision is not None else llm
        decision_model = decision.model if decision is not None else settings.model_analyse
        if llm is None or not decision_model:
            raise AnalysisUnavailable("analysis model is not configured", retryable=False)
        text = _full_text(session, version, arxiv, timestamp)
        language = explanation_language(session)
        paper = session.get(Paper, version.paper_id)
        if paper is None:
            raise ValueError("paper not found")
        outcome = None
        if reader is not None and reader.model != decision_model:
            outcome = _ask_split(
                session,
                reader,
                decision,
                claims,
                text,
                paper.title,
                paper.abstract,
                job_id,
                review_id,
                language=language,
                paper_versions=[version.id],
            )
        elif reader is None and split_active(settings):
            outcome = _ask_split(
                session,
                None,
                None,
                claims,
                text,
                paper.title,
                paper.abstract,
                job_id,
                review_id,
                llm=llm,
                settings=settings,
                language=language,
                paper_versions=[version.id],
            )
        if outcome is None:
            outcome = _ask(
                session,
                llm,
                decision_model,
                claims,
                text,
                job_id,
                review_id,
                connection_id=decision.connection.id if decision is not None else None,
                cost_class=decision.connection.cost_class if decision is not None else "priced",
                language=language,
                composition=_composition(claims, text),
                paper_versions=[version.id],
            )
        if isinstance(outcome, BudgetReached):
            _set_status(screening, "screened_only_budget" if review_id is None else "not_analysed_limit", timestamp)
            return
        if isinstance(outcome, ReplyRejected):
            _set_status(screening, "analysis_failed", timestamp, failure=f"reply_{outcome.reason}")
            return
        _store(session, version.id, claims, outcome, text, paper.abstract, decision_model, timestamp)
        _record_run(
            session,
            version.id,
            decision_model,
            decision.connection.id if decision is not None else None,
            timestamp,
        )
    _set_status(screening, "analysed", timestamp)
    _LOG.info("paper analysed", extra={"paper_version": version.id, "claim_count": len(claims)})


def mark_analysis_failed(session: Session, screening_id: int | None, now: datetime, failure: str = "other") -> None:
    """Record that the analysis gave up after its last attempt, with the category of the failure."""
    screening = session.get(Screening, screening_id) if screening_id is not None else None
    _set_status(screening, "analysis_failed", _iso(now), failure=failure)


def _latest_version(session: Session, paper_version_id: int) -> PaperVersion:
    requested = session.get(PaperVersion, paper_version_id)
    if requested is None:
        raise ValueError("paper version not found")
    paper = session.get(Paper, requested.paper_id)
    if paper is None:
        raise ValueError("paper not found")
    latest = session.scalar(
        select(PaperVersion).where(PaperVersion.paper_id == paper.id, PaperVersion.version == paper.latest_version)
    )
    return latest or requested


def verdicts_reusable(session: Session, version_id: int, claim_ids: list[int]) -> bool:
    covered = set(
        session.scalars(
            select(VerdictRow.claim_id).where(
                VerdictRow.paper_version_id == version_id,
                VerdictRow.stale_reason.is_(None),
                VerdictRow.claim_id.in_(claim_ids),
            )
        )
    )
    return covered == set(claim_ids)


def _full_text(session: Session, version: PaperVersion, arxiv: Any, timestamp: str) -> str:
    stored = session.get(PaperText, version.id)
    if stored is not None:
        return stored.text
    paper = session.get(Paper, version.paper_id)
    if paper is None:
        raise ValueError("paper not found")
    try:
        fetched = arxiv.fetch_full_text(paper.arxiv_id, version.version)
    except ArxivUnavailable as error:
        raise AnalysisUnavailable("full text unavailable", failure="text_unavailable") from error
    text = " ".join(fetched.text.split())
    if not text:
        raise AnalysisUnavailable("full text is empty", retryable=False, failure="text_unavailable")
    session.add(PaperText(paper_version_id=version.id, source=fetched.source, text=text, fetched_at=timestamp))
    session.flush()
    return text


def _ask(
    session: Session,
    llm: Any,
    model: str,
    claims: list[tuple[int, str]],
    text: str,
    job_id: int | None,
    review_id: int | None,
    *,
    connection_id: int | None = None,
    cost_class: str | None = None,
    language: str | None = None,
    composition: Composition | None = None,
    paper_versions: list[int] | None = None,
) -> AnalysisReply | BudgetReached | ReplyRejected:
    return _call(
        session,
        llm,
        model=model,
        system=in_language(ANALYSE_SYSTEM if review_id is None else ANALYSE_REVIEW_SYSTEM, "explanation", language),
        user=analyse_user(claims, truncate_analysis_text(text)),
        schema=AnalysisReply if review_id is None else ReviewAnalysisReply,
        max_tokens=_MAX_TOKENS if review_id is None else _REVIEW_MAX_TOKENS,
        job_id=job_id,
        review_id=review_id,
        connection_id=connection_id,
        cost_class=cost_class,
        composition=composition,
        paper_versions=paper_versions,
    )


def _call[T: BaseModel](
    session: Session,
    llm: Any,
    *,
    model: str,
    system: str,
    user: str,
    schema: type[T],
    max_tokens: int,
    job_id: int | None,
    review_id: int | None,
    connection_id: int | None = None,
    cost_class: str | None = None,
    composition: Composition | None = None,
    paper_versions: list[int] | None = None,
) -> T | BudgetReached | ReplyRejected:
    """One paid analysis-stage call; ``ReplyRejected`` when the model's reply does not match the schema."""
    try:
        result = paid_call(
            session,
            llm,
            stage="analyse",
            model=model,
            job_id=job_id,
            system=system,
            user=user,
            schema=schema,
            max_tokens=max_tokens,
            review_id=review_id,
            connection_id=connection_id,
            cost_class=cost_class or "priced",
            composition=composition,
            paper_versions=paper_versions,
        )
    except PriceUnknown as error:
        raise AnalysisUnavailable(str(error), retryable=False) from error
    except LimitReached:
        raise AnalysisUnavailable(
            "analysis model limit reached", retryable=False, pause_reason="limit_reached"
        ) from None
    except SignInExpired:
        raise AnalysisUnavailable(
            "analysis model sign-in expired", retryable=False, pause_reason="signed_out"
        ) from None
    except ProviderUnavailable as error:
        raise AnalysisUnavailable("analysis model unavailable", failure="provider_unavailable") from error
    except ModelOutputInvalid as invalid:
        result = invalid
    if isinstance(result, ModelOutputInvalid):
        _LOG.warning("analysis reply rejected", extra={"reason": result.reason})
        return ReplyRejected(result.reason)
    return result


def _ask_split(
    session: Session,
    reader: ModelSelection | None,
    decision: ModelSelection | None,
    claims: list[tuple[int, str]],
    text: str,
    title: str,
    abstract: str,
    job_id: int | None,
    review_id: int | None,
    *,
    llm: Any | None = None,
    settings: Setting | None = None,
    language: str | None = None,
    paper_versions: list[int] | None = None,
) -> AnalysisReply | BudgetReached | ReplyRejected | None:
    """Read the paper with the cheap model, then decide with the analysis model.

    Returns ``None`` when the evidence reply is invalid, so the caller falls back to the one-step call.
    """
    reader_llm = reader.llm if reader is not None else llm
    decision_llm = decision.llm if decision is not None else llm
    if reader_llm is None or decision_llm is None:
        raise AnalysisUnavailable("analysis model is not configured", retryable=False)
    if reader is None:
        if settings is None:
            raise AnalysisUnavailable("analysis model is not configured", retryable=False)
        reader_model = str(settings.model_extract)
        decision_model = str(settings.model_analyse)
    else:
        reader_model = reader.model
        decision_model = decision.model if decision is not None else reader.model
    evidence = _call(
        session,
        reader_llm,
        model=reader_model,
        system=EVIDENCE_SYSTEM,
        user=analyse_user(claims, truncate_analysis_text(text)),
        schema=EvidenceReply,
        max_tokens=_EVIDENCE_MAX_TOKENS,
        job_id=job_id,
        review_id=review_id,
        connection_id=reader.connection.id if reader is not None else None,
        cost_class=reader.connection.cost_class if reader is not None else "priced",
        composition=[
            (CompositionKind.CLAIM, len(claims), sum(len(claim) for _, claim in claims)),
            (CompositionKind.FULL_TEXT, 1, len(text)),
        ],
        paper_versions=paper_versions,
    )
    if isinstance(evidence, ReplyRejected):
        _LOG.warning("evidence reply rejected, falling back to one step", extra={"reason": evidence.reason})
        return None
    if isinstance(evidence, BudgetReached):
        return evidence
    return _call(
        session,
        decision_llm,
        model=decision_model,
        system=in_language(DECIDE_SYSTEM if review_id is None else DECIDE_REVIEW_SYSTEM, "explanation", language),
        user=decision_request(claims, title, abstract, evidence),
        schema=AnalysisReply if review_id is None else ReviewAnalysisReply,
        max_tokens=_MAX_TOKENS if review_id is None else _REVIEW_MAX_TOKENS,
        job_id=job_id,
        review_id=review_id,
        connection_id=decision.connection.id if decision is not None else None,
        cost_class=decision.connection.cost_class if decision is not None else "priced",
        composition=[
            (CompositionKind.CLAIM, len(claims), sum(len(claim) for _, claim in claims)),
            (CompositionKind.TITLE, 1, len(title)),
            (CompositionKind.ABSTRACT, 1, len(abstract)),
        ],
        paper_versions=paper_versions,
    )


def _composition(claims: list[tuple[int, str]], text: str) -> Composition:
    """Describe the researcher and paper inputs without retaining their text."""
    return [
        (CompositionKind.CLAIM, len(claims), sum(len(claim) for _, claim in claims)),
        (CompositionKind.FULL_TEXT, 1, len(text)),
    ]


def _store(
    session: Session,
    version_id: int,
    claims: list[tuple[int, str]],
    reply: AnalysisReply,
    text: str,
    abstract: str,
    model: str,
    timestamp: str,
) -> None:
    replied: dict[int, ClaimVerdict] = {}
    for item in reply.verdicts:
        replied.setdefault(item.claim_id, item)
    current = {
        row.claim_id: row
        for row in session.scalars(
            select(VerdictRow)
            .where(VerdictRow.paper_version_id == version_id, VerdictRow.stale_reason.is_(None))
            .order_by(VerdictRow.id)
        )
    }
    for claim_id, _ in claims:
        found = replied.get(claim_id)
        if found is None:
            verdict, quote, explanation = Verdict.UNRELATED, None, None
        else:
            verdict, quote = enforce_evidence(found.verdict, found.quote, text, abstract)
            explanation = found.explanation
        row = current.get(claim_id)
        if row is None:
            session.add(
                VerdictRow(
                    paper_version_id=version_id,
                    claim_id=claim_id,
                    verdict=verdict.value,
                    quote=quote,
                    explanation=explanation,
                    model=model,
                    stale_reason=None,
                    created_at=timestamp,
                )
            )
        else:
            # Re-analysis replaces the current verdict in place; the earlier analysis stays in analysis_runs.
            row.verdict, row.quote, row.explanation = verdict.value, quote, explanation
            row.model, row.created_at = model, timestamp
    session.flush()


def _record_run(session: Session, version_id: int, model: str, connection_id: int | None, timestamp: str) -> None:
    """Add the history line of this analysis; earlier lines stay, the latest one is the current analysis."""
    connection = session.get(AIConnection, connection_id) if connection_id is not None else None
    stored = session.get(PaperText, version_id)
    session.add(
        AnalysisRun(
            paper_version_id=version_id,
            action_id=current_action.get(),
            model=model,
            connection_id=connection_id,
            connection_label=connection.label if connection is not None else None,
            text_source=stored.source if stored is not None else None,
            created_at=timestamp,
        )
    )
    session.flush()


def _set_status(screening: Screening | None, status: str, timestamp: str, *, failure: str | None = None) -> None:
    if screening is not None:
        screening.status = status
        screening.failure_reason = failure
        screening.updated_at = timestamp


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
