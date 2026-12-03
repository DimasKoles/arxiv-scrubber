"""Durable worker handler for extracting claims from a consented draft."""

from __future__ import annotations

import json
from typing import cast

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Job
from arxiv_scrubber.services.drafts import DraftUnavailable, extract_draft, mark_extraction_failed
from arxiv_scrubber.worker.registry import Deps, handler


@handler("extract_draft")
def extract(session: Session, job: Job, deps: Deps) -> None:
    """Extract proposed claims from one draft; give up after the last attempt."""
    payload = cast(dict[str, object], json.loads(job.payload))
    draft_id = payload.get("draft_id")
    if not isinstance(draft_id, int):
        raise ValueError("extract_draft job draft_id must be an integer")
    try:
        extract_draft(session, draft_id, llm=deps.llm, job_id=job.id, now=deps.clock())
    except DraftUnavailable:
        if job.attempts < job.max_attempts:
            raise
        mark_extraction_failed(session, draft_id)
