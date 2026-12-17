"""Durable worker handlers for the initial review: its estimate and its run steps."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import cast

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv import ArxivUnavailable
from arxiv_scrubber.adapters.llm.client import LimitReached, SignInExpired
from arxiv_scrubber.adapters.store.models import Job
from arxiv_scrubber.services.review import (
    WAITING_FOR_ARXIV,
    fail_review,
    limit_review,
    note_error,
    run_estimate,
    run_review,
)
from arxiv_scrubber.worker.registry import Deps, handler

_LOG = logging.getLogger("arxiv_scrubber")


@handler("review_estimate")
def review_estimate(session: Session, job: Job, deps: Deps) -> None:
    """Count the review period's papers and store the cost range."""
    review_id = _review_id(job)
    _guarded(
        session, job, deps, review_id, lambda: run_estimate(session, review_id, source=deps.arxiv, now=deps.clock())
    )


@handler("review_run")
def review_run(session: Session, job: Job, deps: Deps) -> None:
    """Do one step of a running review: list a category, judge a chunk of papers or analyse a few."""
    payload = cast(dict[str, object], json.loads(job.payload))
    review_id = _review_id(job)
    categories, step = payload.get("categories"), payload.get("step")
    if not isinstance(categories, list) or not all(isinstance(value, str) for value in categories):
        raise ValueError("review_run job categories must be a list of strings")
    if not isinstance(step, int):
        raise ValueError("review_run job step must be an integer")
    _guarded(
        session,
        job,
        deps,
        review_id,
        lambda: run_review(
            session,
            review_id,
            cast(list[str], categories),
            step,
            source=deps.arxiv,
            llm=deps.llm,
            embedder=deps.embedder,
            now=deps.clock(),
            job_id=job.id,
            last_attempt=job.attempts >= job.max_attempts,
        ),
    )


def _review_id(job: Job) -> int:
    review_id = cast(dict[str, object], json.loads(job.payload)).get("review_id")
    if not isinstance(review_id, int):
        raise ValueError(f"{job.type} job review_id must be an integer")
    return review_id


def _guarded(session: Session, job: Job, deps: Deps, review_id: int, work: Callable[[], None]) -> None:
    """Run a step; a failure is retried with backoff and shown on the review, and ends it after the last attempt."""
    try:
        work()
    except (LimitReached, SignInExpired):
        session.rollback()
        limit_review(session, review_id, now=deps.clock())
        session.commit()
    except Exception as error:
        session.rollback()
        _LOG.warning("review step failed", extra={"job": job.id, "error_class": type(error).__name__})
        message = WAITING_FOR_ARXIV if isinstance(error, ArxivUnavailable) else "review.stopped"
        detail = _error_detail(error)
        if job.attempts < job.max_attempts:
            note_error(session, review_id, message, detail)
            session.commit()
            raise
        fail_review(session, review_id, message, detail, now=deps.clock())


def _error_detail(error: Exception) -> str:
    """Keep an operator-useful, non-secret failure class and HTTP status on the review."""
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return f"{type(error).__name__} ({status})" if isinstance(status, int) else type(error).__name__
