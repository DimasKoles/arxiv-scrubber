"""Single-process durable job worker."""

from __future__ import annotations

import signal
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv import ArxivHttpSource
from arxiv_scrubber.adapters.embed import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder
from arxiv_scrubber.adapters.llm import from_settings
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.jobs import claim_next, complete, fail
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME
from arxiv_scrubber.adapters.store.models import RoleBinding, Setting
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.logging import configure
from arxiv_scrubber.worker.registry import HANDLERS, Deps, JobPaused
from arxiv_scrubber.worker.scheduler import tick

_EmbedderFactory = Callable[[str, Path], Any]

_shutdown_requested = False


def run(config: AppConfig, *, once: bool = False) -> None:
    """Process durable jobs until asked to stop, or one loop when requested."""
    global _shutdown_requested
    _shutdown_requested = False
    logger = configure("worker")
    engine = make_engine(config.data_dir / DATABASE_FILENAME)
    sessions = session_factory(engine)
    deps = Deps(
        arxiv=ArxivHttpSource(contact_email=config.contact_email),
        llm=None,
        embedder=LazyEmbedder(config.data_dir / "models"),
        clock=_utcnow,
    )
    previous_handlers = _install_signal_handlers()
    try:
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
                    complete(session, active_job)
                    session.commit()
                logger.info("job completed", extra={"job": job.id})
            except Exception as error:
                with sessions.begin() as session:
                    active_job = session.merge(job)
                    fail(session, active_job, type(error).__name__, deps.clock())
                logger.warning("job failed", extra={"job": job.id, "error_class": type(error).__name__})
            if once:
                return
    finally:
        _restore_signal_handlers(previous_handlers)
        engine.dispose()


class LazyEmbedder:
    """Load the local embedding model on first use, once per process; loading takes seconds."""

    def __init__(self, cache_dir: Path, factory: _EmbedderFactory | None = None) -> None:
        self._cache_dir = cache_dir
        self._factory = factory or (lambda name, cache: SentenceTransformerEmbedder(name, cache_dir=cache))
        self._model_name = DEFAULT_MODEL_NAME
        self._embedder: Any = None

    def use_model(self, model_name: str | None) -> None:
        """Remember the configured model name; takes effect at the first load."""
        if model_name and self._embedder is None:
            self._model_name = model_name

    def _loaded(self) -> Any:
        if self._embedder is None:
            self._embedder = self._factory(self._model_name, self._cache_dir)
        return self._embedder

    @property
    def dim(self) -> int:
        return int(self._loaded().dim)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return list(self._loaded().embed(texts))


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
