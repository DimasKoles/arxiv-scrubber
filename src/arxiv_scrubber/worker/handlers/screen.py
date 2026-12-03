"""Durable worker handlers for profile embedding and announcement screening."""

from __future__ import annotations

import json
from typing import cast

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv.source import FullText
from arxiv_scrubber.adapters.llm.client import LimitReached, SignInExpired
from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, model_for
from arxiv_scrubber.adapters.store.jobs import pause
from arxiv_scrubber.adapters.store.models import Announcement, Job, Search
from arxiv_scrubber.services.judge import FullTextFetcher
from arxiv_scrubber.services.schedule import next_digest_run
from arxiv_scrubber.services.screen import embed_profile, screen_announcement, screen_search, screen_search_limit
from arxiv_scrubber.worker.registry import Deps, JobPaused, handler

_PAUSE_NOTES = {
    "limit_reached": "The model limit was reached; the unprocessed papers are waiting for the next run.",
    "signed_out": "The model sign-in expired; the unprocessed papers are waiting until you sign in again.",
}


def _full_text(deps: Deps) -> FullTextFetcher:
    return lambda arxiv_id, version: cast(FullText, deps.arxiv.fetch_full_text(arxiv_id, version))


@handler("embed_profile")
def embed_profile_job(session: Session, _: Job, deps: Deps) -> None:
    """Re-embed the researcher's topics, keywords and claims."""
    embed_profile(session, deps.embedder)


@handler("screen")
def screen(session: Session, job: Job, deps: Deps) -> None:
    """Rank and score the papers of one announcement or historical search."""
    payload = cast(dict[str, object], json.loads(job.payload))
    announcement_id = payload.get("announcement_id")
    if not isinstance(announcement_id, int):
        search_id = payload.get("search_id")
        paper_ids = payload.get("paper_ids")
        valid_paper_ids = isinstance(paper_ids, list) and all(isinstance(value, int) for value in paper_ids)
        if not isinstance(search_id, int) or not valid_paper_ids:
            raise ValueError("screen job search_id and paper_ids must be valid")
        try:
            selected = model_for(session, "screen") if deps.llm is None else None
        except ModelRoleUnavailable as error:
            search = session.get(Search, search_id)
            if search is not None:
                search.status, search.last_error = "failed", str(error)
            return
        try:
            screen_search(
                session,
                search_id,
                cast(list[int], paper_ids),
                embedder=deps.embedder,
                llm=selected.llm if selected is not None else deps.llm,
                now=deps.clock(),
                full_text=_full_text(deps),
                job_id=job.id,
                model=selected.model if selected is not None else None,
                connection_id=selected.connection.id if selected is not None else None,
                cost_class=(selected.connection.cost_class if selected is not None else None) or "priced",
            )
        except (LimitReached, SignInExpired):
            screen_search_limit(session, search_id, deps.clock())
        return
    try:
        selected = model_for(session, "screen") if deps.llm is None else None
    except ModelRoleUnavailable as error:
        announcement = session.get(Announcement, announcement_id)
        if announcement is not None:
            announcement.last_error = str(error)
        pause(session, job, next_digest_run(session, deps.clock()), "signed_out")
        raise JobPaused from None
    try:
        screen_announcement(
            session,
            announcement_id,
            embedder=deps.embedder,
            llm=selected.llm if selected is not None else deps.llm,
            now=deps.clock(),
            full_text=_full_text(deps),
            job_id=job.id,
            model=selected.model if selected is not None else None,
            connection_id=selected.connection.id if selected is not None else None,
            cost_class=(selected.connection.cost_class if selected is not None else None) or "priced",
        )
    except (LimitReached, SignInExpired) as error:
        reason = "limit_reached" if isinstance(error, LimitReached) else "signed_out"
        announcement = session.get(Announcement, announcement_id)
        if announcement is not None:
            announcement.last_error = _PAUSE_NOTES[reason]
        pause(session, job, next_digest_run(session, deps.clock()), reason)
        raise JobPaused from None
