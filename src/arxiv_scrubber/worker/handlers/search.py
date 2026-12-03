"""Durable handler for historical on-demand searches."""

from __future__ import annotations

import json
from typing import cast

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Job
from arxiv_scrubber.services.search import run_search
from arxiv_scrubber.worker.registry import Deps, handler


@handler("search")
def search(session: Session, job: Job, deps: Deps) -> None:
    """Fetch one period and queue its screening job."""
    payload = cast(dict[str, object], json.loads(job.payload))
    search_id = payload.get("search_id")
    if not isinstance(search_id, int):
        raise ValueError("search job search_id must be an integer")
    run_search(session, search_id, source=deps.arxiv, now=deps.clock())
