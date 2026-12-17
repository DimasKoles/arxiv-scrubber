"""Judge papers on topic and method relevance in batches, reading the full text only when needed."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable, FullText
from arxiv_scrubber.adapters.llm.client import ChatModel, LimitReached, ModelOutputInvalid, SignInExpired
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Claim,
    Judgement,
    Paper,
    PaperText,
    PaperVersion,
    ProfileTopic,
)
from arxiv_scrubber.domain.composition import CompositionKind
from arxiv_scrubber.domain.relevance import Relation
from arxiv_scrubber.services.actions import current_action
from arxiv_scrubber.services.budget import BudgetReached, paid_call
from arxiv_scrubber.services.profile import fingerprint
from arxiv_scrubber.services.prompts import JUDGE_SYSTEM, explanation_language, in_language, judge_user

_LOG = logging.getLogger("arxiv_scrubber")
JUDGE_BATCH_SIZE = 8
JUDGE_TOKENS_PER_PAPER = 200
JUDGE_BASE_TOKENS = 100
_REASON_MAX = 300
_FULL_TEXT_NOTE = " Full text read."

JudgeStatus = Literal["judged", "judge_failed", "not_judged_limit"]


class JudgedPaper(BaseModel):
    """One paper's entry in a fixed-schema judgement reply."""

    id: int
    topic: int = Field(ge=0, le=100)
    method: int = Field(ge=0, le=100)
    relation: Relation
    reason: str = Field(max_length=_REASON_MAX)
    needs_full_text: bool
    matched_method: str | None = None


class JudgeReply(BaseModel):
    """The fixed schema of a paid judgement reply."""

    papers: list[JudgedPaper]


@dataclass(frozen=True)
class JudgeResult:
    """The outcome for one paper; scores are set only when ``status`` is ``judged``."""

    paper_version_id: int
    status: JudgeStatus
    topic_score: int = 0
    method_score: int = 0
    relation: Relation | None = None
    reason: str = ""
    full_text_read: bool = False
    matched_method: str | None = None


FullTextFetcher = Callable[[str, int], FullText]


@dataclass(frozen=True)
class _Profile:
    topics: list[str]
    keywords: list[str]
    methods: list[str]
    claims: list[str]


@dataclass(frozen=True)
class _Item:
    version_id: int
    arxiv_id: str
    version: int
    title: str
    abstract: str


class _Stop(Exception):
    """The spending limit was reached; no further paid call can be made."""


def judge(
    session: Session,
    llm: ChatModel,
    papers: Sequence[Paper],
    *,
    model: str,
    review_id: int | None = None,
    job_id: int | None = None,
    now: datetime,
    full_text: FullTextFetcher,
    batch_size: int = JUDGE_BATCH_SIZE,
    connection_id: int | None = None,
    cost_class: str = "priced",
    on_batch: Callable[[dict[int, JudgeResult]], None] | None = None,
) -> list[JudgeResult]:
    """Judge the latest version of each paper against the profile and return one result per paper, in order.

    Judgements already stored for the current profile fingerprint are reused for free. The rest are judged
    ``batch_size`` papers per call; a paper the model cannot settle from its abstract is judged again alone on its
    full text. Papers left when the spending limit is reached come back as ``not_judged_limit``, papers whose reply
    stays invalid as ``judge_failed``. Provider failures propagate to the caller. ``on_batch`` gets the results so far
    after the stored judgements are read and after every model batch, so the caller can show progress.
    """
    timestamp = _iso(now)
    items = _items(session, papers)
    profile_fingerprint = fingerprint(session)
    profile = _profile(session)
    results: dict[int, JudgeResult] = {}
    for item in items:
        cached = session.get(Judgement, (item.version_id, profile_fingerprint))
        if cached is not None:
            results[item.version_id] = _from_row(cached)
    pending = [item for item in items if item.version_id not in results]
    run = _Run(
        session,
        llm,
        profile,
        model,
        review_id,
        job_id,
        full_text,
        profile_fingerprint,
        timestamp,
        connection_id,
        cost_class,
        in_language(JUDGE_SYSTEM, "reason", explanation_language(session)),
    )
    if on_batch is not None and results:
        on_batch(results)
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        try:
            run.judge_batch(batch, results)
            if on_batch is not None:
                on_batch(results)
        except _Stop:
            for item in pending[start:]:
                results.setdefault(item.version_id, JudgeResult(item.version_id, "not_judged_limit"))
            break
        except (LimitReached, SignInExpired):
            session.commit()  # the judgements already paid for stay stored
            raise
    session.flush()
    _LOG.info(
        "papers judged",
        extra={"paper_count": len(items), "judged_count": len(pending), "cached_count": len(items) - len(pending)},
    )
    return [results[item.version_id] for item in items]


class _Run:
    def __init__(
        self,
        session: Session,
        llm: ChatModel,
        profile: _Profile,
        model: str,
        review_id: int | None,
        job_id: int | None,
        full_text: FullTextFetcher,
        profile_fingerprint: str,
        timestamp: str,
        connection_id: int | None,
        cost_class: str,
        system: str,
    ) -> None:
        self._session = session
        self._llm = llm
        self._profile = profile
        self._model = model
        self._review_id = review_id
        self._job_id = job_id
        self._full_text = full_text
        self._fingerprint = profile_fingerprint
        self._timestamp = timestamp
        self._connection_id = connection_id
        self._cost_class = cost_class
        self._system = system

    def judge_batch(self, batch: list[_Item], results: dict[int, JudgeResult]) -> None:
        """Add one result per paper of the batch to ``results``; raises ``_Stop`` when the limit is reached."""
        replies = self._ask(batch)
        for item in batch:
            reply = replies[item.version_id] if replies is not None else None
            if replies is None:
                single = self._ask([item])
                reply = single[item.version_id] if single is not None else None
            results[item.version_id] = (
                JudgeResult(item.version_id, "judge_failed") if reply is None else self._finish(item, reply)
            )

    def _finish(self, item: _Item, reply: JudgedPaper) -> JudgeResult:
        result = _to_result(item.version_id, reply, self._profile.methods, full_text_read=False)
        if reply.needs_full_text:
            text = self._text(item)
            if text is not None:  # without a full text the abstract judgement stands
                replies = self._ask([item], paper_text=text)  # a reached limit propagates, nothing is stored
                if replies is None:
                    return JudgeResult(item.version_id, "judge_failed")
                result = _to_result(
                    item.version_id, replies[item.version_id], self._profile.methods, full_text_read=True
                )
        self._store(result)
        return result

    def _ask(self, batch: list[_Item], *, paper_text: str | None = None) -> dict[int, JudgedPaper] | None:
        user = judge_user(
            self._profile.topics,
            self._profile.keywords,
            self._profile.methods,
            self._profile.claims,
            [(item.version_id, item.title, item.abstract) for item in batch],
            paper_text=paper_text,
        )
        try:
            outcome = paid_call(
                self._session,
                self._llm,
                stage="judge",
                model=self._model,
                job_id=self._job_id,
                system=self._system,
                user=user,
                schema=JudgeReply,
                max_tokens=JUDGE_BASE_TOKENS + JUDGE_TOKENS_PER_PAPER * len(batch),
                review_id=self._review_id,
                connection_id=self._connection_id,
                cost_class=self._cost_class,
                composition=[
                    (
                        CompositionKind.FULL_TEXT if paper_text is not None else CompositionKind.ABSTRACT,
                        len(batch),
                        len(paper_text) if paper_text is not None else sum(len(item.abstract) for item in batch),
                    )
                ],
                paper_versions=[item.version_id for item in batch],
            )
        except ModelOutputInvalid:
            outcome = None
        if isinstance(outcome, BudgetReached):
            raise _Stop
        if not isinstance(outcome, JudgeReply):
            _LOG.warning("judgement reply rejected")
            return None
        by_id = {entry.id: entry for entry in outcome.papers}
        if len(outcome.papers) != len(batch) or set(by_id) != {item.version_id for item in batch}:
            _LOG.warning("judgement reply does not match the requested papers")
            return None
        return by_id

    def _text(self, item: _Item) -> str | None:
        stored = self._session.get(PaperText, item.version_id)
        if stored is not None:
            return stored.text
        try:
            fetched = self._full_text(item.arxiv_id, item.version)
        except ArxivUnavailable:
            return None
        text = " ".join(fetched.text.split())
        if not text:
            return None
        self._session.add(
            PaperText(paper_version_id=item.version_id, source=fetched.source, text=text, fetched_at=self._timestamp)
        )
        self._session.flush()
        return text

    def _store(self, result: JudgeResult) -> None:
        if result.relation is None:
            raise ValueError("only a judged paper is stored")
        connection = self._session.get(AIConnection, self._connection_id) if self._connection_id is not None else None
        self._session.add(
            Judgement(
                paper_version_id=result.paper_version_id,
                profile_fingerprint=self._fingerprint,
                topic_score=result.topic_score,
                method_score=result.method_score,
                relation=result.relation.value,
                reason=result.reason,
                full_text_read=int(result.full_text_read),
                matched_method=result.matched_method,
                model=self._model,
                connection_id=self._connection_id,
                connection_label=connection.label if connection is not None else None,
                action_id=current_action.get(),
                created_at=self._timestamp,
            )
        )
        self._session.flush()


def _profile_method(value: str | None, methods: Sequence[str]) -> str | None:
    """Return the profile's own spelling of the method the model named, or None when it names no profile method."""
    if value is None:
        return None
    wanted = value.strip().casefold()
    return next((method for method in methods if method.strip().casefold() == wanted), None)


def _to_result(version_id: int, reply: JudgedPaper, methods: Sequence[str], *, full_text_read: bool) -> JudgeResult:
    reason = reply.reason
    if max(reply.topic, reply.method) >= 70 and "no shared topic" in reason.casefold():
        _LOG.warning(
            "judgement explanation contradicts high score",
            extra={"paper_version_id": version_id, "topic_score": reply.topic, "method_score": reply.method},
        )
    if full_text_read:
        reason = reason[: _REASON_MAX - len(_FULL_TEXT_NOTE)].rstrip() + _FULL_TEXT_NOTE
    return JudgeResult(
        version_id,
        "judged",
        topic_score=reply.topic,
        method_score=reply.method,
        relation=reply.relation,
        reason=reason,
        full_text_read=full_text_read,
        matched_method=_profile_method(reply.matched_method, methods),
    )


def stored_judgement(session: Session, paper_version_id: int) -> JudgeResult | None:
    """Return the judgement stored for a paper version under the current profile, if any."""
    row = session.get(Judgement, (paper_version_id, fingerprint(session)))
    return _from_row(row) if row is not None else None


def _from_row(row: Judgement) -> JudgeResult:
    return JudgeResult(
        row.paper_version_id,
        "judged",
        topic_score=row.topic_score,
        method_score=row.method_score,
        relation=Relation(row.relation),
        reason=row.reason,
        full_text_read=bool(row.full_text_read),
        matched_method=row.matched_method,
    )


def _items(session: Session, papers: Sequence[Paper]) -> list[_Item]:
    items: dict[int, _Item] = {}
    for paper in papers:
        version_id = session.scalar(
            select(PaperVersion.id).where(
                PaperVersion.paper_id == paper.id, PaperVersion.version == paper.latest_version
            )
        )
        if version_id is None:
            raise ValueError("paper version not found")
        items.setdefault(
            version_id, _Item(version_id, paper.arxiv_id, paper.latest_version, paper.title, paper.abstract)
        )
    return list(items.values())


def _profile(session: Session) -> _Profile:
    def topics(kind: str) -> list[str]:
        return list(
            session.scalars(select(ProfileTopic.text).where(ProfileTopic.kind == kind).order_by(ProfileTopic.id))
        )

    claims = list(session.scalars(select(Claim.text).where(Claim.deleted_at.is_(None)).order_by(Claim.id)))
    return _Profile(topics("topic"), topics("keyword"), topics("method"), claims)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
