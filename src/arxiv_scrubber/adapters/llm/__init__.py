"""OpenAI-compatible model client, cost accounting, and output parsing adapters."""

from __future__ import annotations

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.client import ChatModel, OpenAICompatibleChat
from arxiv_scrubber.adapters.store.models import Setting


def from_settings(session: Session, *, client: httpx.Client | None = None) -> ChatModel | None:
    """Build a chat model only when both provider settings are configured.

    Clients for the same base URL share one 24 h ``/models`` price cache, so building a client per call is cheap.
    """
    settings = session.scalar(select(Setting).where(Setting.id == 1))
    if settings is None or not settings.provider_base_url or not settings.provider_api_key:
        return None
    return OpenAICompatibleChat(settings.provider_base_url, settings.provider_api_key, client=client)
