"""Durable handler for own-paper imports."""

from __future__ import annotations

import json
from typing import cast

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Job
from arxiv_scrubber.services.imports import run_import
from arxiv_scrubber.worker.registry import Deps, handler


@handler("import_papers")
def import_papers(session: Session, job: Job, deps: Deps) -> None:
    """Look up one import's papers and save extraction proposals."""
    payload = cast(dict[str, object], json.loads(job.payload))
    import_id = payload.get("import_id")
    if not isinstance(import_id, int):
        raise ValueError("import job import_id must be an integer")
    run_import(session, import_id, source=deps.arxiv, llm=deps.llm, now=deps.clock(), job_id=job.id)
