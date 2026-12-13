"""The blocking notice a page shows before its form when the action needs a model connection that is missing."""

from __future__ import annotations

from typing import TypedDict

from fastapi import Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, model_for
from arxiv_scrubber.adapters.store.models import AIConnection
from arxiv_scrubber.services.connections import LimitPause, limit_pauses
from arxiv_scrubber.web.messages import role_name
from arxiv_scrubber.web.templating import translator


class ModelNotice(TypedDict):
    role: str
    page: str
    has_connections: bool
    pause: LimitPause | None


def model_notice(request: Request, session: Session, page: str, *stages: str) -> ModelNotice | None:
    """Name the first role a page's stages cannot get a working connection for, or ``None`` when all are ready.

    The services keep their own check on submit; this only lets the page say so before the Researcher fills the form.
    """
    for stage in stages:
        try:
            model_for(session, stage)
        except ModelRoleUnavailable as error:
            pause = next((pause for pause in limit_pauses(session) if pause.role == error.role), None)
            return {
                "role": role_name(error.role, translator(request)),
                "page": page,
                "has_connections": session.scalar(select(AIConnection.id).limit(1)) is not None,
                "pause": pause,
            }
    return None
