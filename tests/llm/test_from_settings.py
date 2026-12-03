"""Tests for building a chat model from stored provider settings."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.llm import from_settings
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.config import AppConfig


def _sessions(tmp_path: Path, *, base_url: str | None, api_key: str | None) -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=100,
                top_n=40,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=0,
                updated_at="2026-01-01T00:00:00Z",
                provider_base_url=base_url,
                provider_api_key=api_key,
            )
        )
    return sessions


@pytest.mark.parametrize(
    ("base_url", "api_key"),
    [(None, "key"), ("https://provider.test/v1", None), ("", "key"), ("https://provider.test/v1", "")],
)
def test_from_settings_needs_both_url_and_key(tmp_path: Path, base_url: str | None, api_key: str | None) -> None:
    sessions = _sessions(tmp_path, base_url=base_url, api_key=api_key)
    with sessions() as session:
        assert from_settings(session) is None


def test_second_client_within_24_hours_makes_no_models_request(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, base_url="https://provider.test/v1", api_key="key")
    model_requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal model_requests
        model_requests += 1
        return httpx.Response(
            200, json={"data": [{"id": "model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}
        )

    transport = httpx.MockTransport(handler)
    with sessions() as session:
        first = from_settings(session, client=httpx.Client(transport=transport))
        second = from_settings(session, client=httpx.Client(transport=transport))

    assert first is not None and second is not None
    assert first.estimate_micros(model="model", prompt_chars=16, max_tokens=10) == 24
    assert second.estimate_micros(model="model", prompt_chars=16, max_tokens=10) == 24
    assert model_requests == 1
