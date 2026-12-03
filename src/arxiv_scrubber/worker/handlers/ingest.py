"""Durable worker handlers for announcement ingestion."""

from __future__ import annotations

import json
from typing import cast

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Job
from arxiv_scrubber.services.ingest import ingest_announcement, listing_item_from_payload, poll_announcements
from arxiv_scrubber.services.screen import rank_announcement
from arxiv_scrubber.worker.registry import Deps, handler


@handler("poll_announcements")
def poll(session: Session, _: Job, deps: Deps) -> None:
    """Poll subscribed feeds and enqueue new listing ingestion."""
    poll_announcements(session, deps.arxiv, deps.clock())


@handler("ingest_announcement")
def ingest(session: Session, job: Job, deps: Deps) -> None:
    """Persist the listing snapshot captured by the polling job and rank its papers for free (AC-13)."""
    payload = cast(dict[str, object], json.loads(job.payload))
    raw_items = cast(list[dict[str, object]], payload["items"])
    announcement_id = payload["announcement_id"]
    if not isinstance(announcement_id, int):
        raise ValueError("ingest job announcement_id must be an integer")
    ingest_announcement(
        session,
        announcement_id,
        [listing_item_from_payload(item) for item in raw_items],
        deps.clock(),
    )
    rank_announcement(session, announcement_id, embedder=deps.embedder, now=deps.clock())
