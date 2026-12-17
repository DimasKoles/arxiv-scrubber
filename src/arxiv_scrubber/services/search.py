"""Create and run durable on-demand searches over historical arXiv papers."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv import ArxivSource, ArxivUnavailable, PaperMeta
from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, model_for
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import (
    Job,
    Paper,
    PaperVersion,
    ProfileCategory,
    RoleBinding,
    Search,
    Setting,
    Verdict,
)
from arxiv_scrubber.domain.errors import SearchInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.search import validate_period
from arxiv_scrubber.services.actions import action_context, current_action, open_action, set_unit_count

_PERIOD_ATTEMPTS = 3


def start_search(session: Session, start: date, end: date, *, now: datetime) -> Search:
    """Validate a requested period and enqueue one active search for its profile revision."""
    validate_period(start, end)
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")
    if session.scalar(select(RoleBinding.role).limit(1)) is not None or not settings.model_screen:
        try:
            model_for(session, "screen")
        except ModelRoleUnavailable as error:
            raise SearchInvalid(Message("model.role_unavailable", {"role": error.role})) from error
    key = f"search:{start.isoformat()}:{end.isoformat()}:{settings.profile_revision}"
    active = session.scalar(
        select(Job).where(Job.idempotency_key == key, Job.status.in_(("queued", "running"))).order_by(Job.id)
    )
    if active is not None:
        existing = session.get(Search, _search_id(active))
        if existing is not None:
            return existing

    search = Search(
        period_start=start.isoformat(),
        period_end=end.isoformat(),
        status="queued",
        last_error=None,
        created_at=_iso(now),
        finished_at=None,
    )
    session.add(search)
    session.flush()
    action = open_action(session, "period_search", "button", ("search", search.id), now=now)
    with action_context(action.id):
        job = enqueue(session, "search", {"search_id": search.id}, idempotency_key=key, run_at=now)
    if job is None:
        session.delete(action)
        session.delete(search)
        session.flush()
        active = session.scalar(select(Job).where(Job.idempotency_key == key, Job.status.in_(("queued", "running"))))
        if active is None:
            raise RuntimeError("search job was not created")
        existing = session.get(Search, _search_id(active))
        if existing is None:
            raise RuntimeError("search job has no search")
        return existing
    job.max_attempts = _PERIOD_ATTEMPTS
    return search


def run_search(session: Session, search_id: int, *, source: ArxivSource, now: datetime) -> None:
    """Store every period paper, then queue its budgeted screening pass."""
    search = session.get(Search, search_id)
    if search is None:
        raise ValueError("search not found")
    start, end = date.fromisoformat(search.period_start), date.fromisoformat(search.period_end)
    search.status, search.last_error = "running", None
    paper_ids: set[int] = set()
    for category in session.scalars(select(ProfileCategory.category).order_by(ProfileCategory.category)):
        try:
            for paper in _period_with_retries(source, category, start, end):
                paper_ids.add(_store_paper(session, paper, now))
        except ArxivUnavailable as error:
            search.status, search.last_error, search.finished_at = "failed", str(error), _iso(now)
            break
    set_unit_count(session, current_action.get(), len(paper_ids))
    enqueue(
        session,
        "screen",
        {"search_id": search.id, "paper_ids": sorted(paper_ids)},
        idempotency_key=f"screen:search:{search.id}",
        run_at=now,
    )


def _period_with_retries(source: ArxivSource, category: str, start: date, end: date) -> Iterator[PaperMeta]:
    """Yield a category listing, retrying temporary arXiv failures with backoff."""
    for attempt in range(_PERIOD_ATTEMPTS):
        try:
            yield from source.list_period(category, start, end)
            return
        except ArxivUnavailable:
            if attempt == _PERIOD_ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)


def _store_paper(session: Session, item: PaperMeta, now: datetime) -> int:
    """Upsert one API result using the same paper/version rules as announcements."""
    timestamp = _iso(now)
    paper = session.scalar(select(Paper).where(Paper.arxiv_id == item.arxiv_id))
    previous_version = paper.latest_version if paper is not None else None
    if paper is None:
        paper = Paper(
            arxiv_id=item.arxiv_id,
            latest_version=item.version,
            title=item.title,
            abstract=item.abstract,
            authors=json.dumps(item.authors, separators=(",", ":")),
            categories=json.dumps(item.categories, separators=(",", ":")),
            submitted_at=_iso(item.submitted_at) if item.submitted_at is not None else None,
            created_at=timestamp,
            updated_at=timestamp,
        )
        session.add(paper)
        session.flush()
    elif item.version >= paper.latest_version:
        paper.latest_version, paper.title, paper.abstract = item.version, item.title, item.abstract
        paper.authors = json.dumps(item.authors, separators=(",", ":"))
        paper.categories = json.dumps(item.categories, separators=(",", ":"))
        paper.submitted_at = _iso(item.submitted_at) if item.submitted_at is not None else None
        paper.updated_at = timestamp
    version = session.scalar(
        select(PaperVersion).where(PaperVersion.paper_id == paper.id, PaperVersion.version == item.version)
    )
    if version is None:
        session.add(PaperVersion(paper_id=paper.id, version=item.version, created_at=timestamp))
    if previous_version is not None and item.version > previous_version:
        session.execute(
            update(Verdict)
            .where(
                Verdict.stale_reason.is_(None),
                Verdict.paper_version_id.in_(
                    select(PaperVersion.id).where(
                        PaperVersion.paper_id == paper.id, PaperVersion.version < item.version
                    )
                ),
            )
            .values(stale_reason="new_version")
        )
    session.flush()
    return paper.id


def _search_id(job: Job) -> int:
    payload = json.loads(job.payload)
    value = payload.get("search_id") if isinstance(payload, dict) else None
    if not isinstance(value, int):
        raise ValueError("search job search_id must be an integer")
    return value


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
