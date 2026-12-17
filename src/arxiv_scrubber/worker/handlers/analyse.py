"""Durable worker handler for deep analysis of one paper."""

from __future__ import annotations

import json
from typing import cast

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.jobs import pause
from arxiv_scrubber.adapters.store.models import Job
from arxiv_scrubber.services.analyse import AnalysisUnavailable, analyse_paper, mark_analysis_failed
from arxiv_scrubber.services.schedule import next_digest_run
from arxiv_scrubber.worker.registry import Deps, JobPaused, handler


@handler("analyse_paper")
def analyse(session: Session, job: Job, deps: Deps) -> None:
    """Analyse one paper version against the claims; give up after the last attempt."""
    payload = cast(dict[str, object], json.loads(job.payload))
    version_id = payload["paper_version_id"]
    screening_id = payload.get("screening_id")
    if not isinstance(version_id, int):
        raise ValueError("analyse_paper job paper_version_id must be an integer")
    if screening_id is not None and not isinstance(screening_id, int):
        raise ValueError("analyse_paper job screening_id must be an integer")
    try:
        analyse_paper(
            session,
            version_id,
            screening_id=screening_id,
            arxiv=deps.arxiv,
            llm=deps.llm,
            now=deps.clock(),
            job_id=job.id,
        )
    except AnalysisUnavailable as error:
        if error.pause_reason is not None:
            pause(session, job, next_digest_run(session, deps.clock()), error.pause_reason, now=deps.clock())
            raise JobPaused from error
        if job.attempts < job.max_attempts:
            raise
        mark_analysis_failed(session, screening_id, deps.clock(), error.failure)
