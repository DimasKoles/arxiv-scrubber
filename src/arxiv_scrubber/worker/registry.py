"""Job-handler registration and the worker dependency container."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Job, JobEvent, SigninAttempt

Handler = Callable[[Session, Job, "Deps"], None]


class JobPaused(Exception):
    """A handler deliberately requeued its current digest job without consuming an attempt."""


@dataclass(frozen=True)
class Deps:
    """Adapters made available to every job handler."""

    arxiv: Any
    llm: Any
    embedder: Any
    clock: Callable[[], datetime]


HANDLERS: dict[str, Handler] = {}


def handler(type: str) -> Callable[[Handler], Handler]:
    """Register a handler for one durable job type."""

    def register(function: Handler) -> Handler:
        HANDLERS[type] = function
        return function

    return register


@handler("housekeeping")
def housekeeping(session: Session, _: Job, deps: Deps) -> None:
    """Remove expired sign-in attempts, job events, and completed job records."""
    now = deps.clock().astimezone(UTC)
    signin_cutoff = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    jobs_cutoff = (now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    events_cutoff = (now - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    session.execute(delete(SigninAttempt).where(SigninAttempt.attempted_at < signin_cutoff))
    session.execute(delete(JobEvent).where(JobEvent.at < events_cutoff))
    session.execute(
        delete(Job).where(
            Job.status.in_(("done", "failed")),
            Job.finished_at.is_not(None),
            Job.finished_at < jobs_cutoff,
        )
    )


from arxiv_scrubber.worker.handlers import analyse as _analyse  # noqa: E402, F401
from arxiv_scrubber.worker.handlers import drafts as _drafts  # noqa: E402, F401
from arxiv_scrubber.worker.handlers import imports as _imports  # noqa: E402, F401
from arxiv_scrubber.worker.handlers import ingest as _ingest  # noqa: E402, F401
from arxiv_scrubber.worker.handlers import review as _review  # noqa: E402, F401
from arxiv_scrubber.worker.handlers import screen as _screen  # noqa: E402, F401
from arxiv_scrubber.worker.handlers import search as _search  # noqa: E402, F401
