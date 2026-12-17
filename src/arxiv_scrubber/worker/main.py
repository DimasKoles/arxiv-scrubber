"""Single-process durable job worker."""

from __future__ import annotations

import signal
import time
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from types import FrameType
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv import ArxivHttpSource
from arxiv_scrubber.adapters.embed import LazyEmbedder
from arxiv_scrubber.adapters.llm import from_settings
from arxiv_scrubber.adapters.llm.client import set_price_writer
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import claim_next, complete, fail, reclaim_interrupted
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME
from arxiv_scrubber.adapters.store.models import RoleBinding, Setting
from arxiv_scrubber.adapters.store.provider_prices import save as save_provider_prices
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.logging import configure
from arxiv_scrubber.services.actions import action_context, close_when_last_job_ends
from arxiv_scrubber.worker.registry import HANDLERS, Deps, JobPaused
from arxiv_scrubber.worker.scheduler import tick

_shutdown_requested = False


def run(config: AppConfig, *, once: bool = False) -> None:
    """Process durable jobs until asked to stop, or one loop when requested."""
    global _shutdown_requested
    _shutdown_requested = False
    logger = configure("worker")
    engine = make_engine(config.data_dir / DATABASE_FILENAME)
    sessions = session_factory(engine)
    set_price_writer(lambda base_url, prices: _save_prices(sessions, base_url, prices))
    deps = Deps(
        arxiv=ArxivHttpSource(contact_email=config.contact_email),
        llm=None,
        embedder=LazyEmbedder(config.data_dir / "models"),
        clock=_utcnow,
    )
    previous_handlers = _install_signal_handlers()
    try:
        with sessions.begin() as session:
            reclaim_interrupted(session, deps.clock())
        while not _shutdown_requested:
            now = deps.clock()
            with sessions.begin() as session:
                tick(session, now)
                job = claim_next(session, now)
            if job is None:
                if once:
                    return
                time.sleep(2)
                continue

            try:
                # A plain session, not begin(): paid_call commits its ledger rows inside the handler so a
                # reservation is durable before the model call. Uncommitted work is rolled back on failure.
                with sessions() as session:
                    active_job = session.merge(job)
                    registered = HANDLERS.get(active_job.type)
                    if registered is None:
                        raise ValueError("unknown job type")
                    with action_context(active_job.action_id):
                        try:
                            registered(session, active_job, _job_deps(deps, session))
                        except JobPaused:
                            session.commit()
                            logger.info(
                                "job paused",
                                extra={
                                    "job": job.id,
                                    "reason": active_job.paused_reason,
                                    "resume_at": active_job.next_run_at,
                                },
                            )
                            if once:
                                return
                            continue
                        complete(session, active_job, now=deps.clock())
                        close_when_last_job_ends(session, active_job.action_id, now=deps.clock())
                        session.commit()
                logger.info("job completed", extra={"job": job.id})
            except Exception as error:
                with sessions.begin() as session:
                    active_job = session.merge(job)
                    fail(session, active_job, type(error).__name__, deps.clock())
                    if active_job.status == "failed":
                        close_when_last_job_ends(session, active_job.action_id, now=deps.clock())
                logger.warning("job failed", extra={"job": job.id, "error_class": type(error).__name__})
            if once:
                return
    finally:
        _restore_signal_handlers(previous_handlers)
        engine.dispose()


def _job_deps(deps: Deps, session: Session) -> Deps:
    """Give legacy jobs their saved client; role-bound services otherwise resolve their own model."""
    if isinstance(deps.embedder, LazyEmbedder):
        settings = session.get(Setting, 1)
        deps.embedder.use_model(settings.embedding_model if settings is not None else None)
    if deps.llm is not None or session.scalar(select(RoleBinding.role).limit(1)) is not None:
        return deps
    return replace(deps, llm=from_settings(session))


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _save_prices(sessions: sessionmaker[Session], base_url: str, prices: dict[str, tuple[Decimal, Decimal]]) -> None:
    with sessions.begin() as session:
        save_provider_prices(session, base_url, prices)


def _install_signal_handlers() -> dict[int, Any]:
    if signal.getsignal(signal.SIGINT) is None:
        return {}
    previous: dict[int, Any] = {}
    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, _request_shutdown)
    return previous


def _restore_signal_handlers(previous: dict[int, Any]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def _request_shutdown(_: int, __: FrameType | None) -> None:
    global _shutdown_requested
    _shutdown_requested = True
