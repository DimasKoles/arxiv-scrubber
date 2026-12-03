"""Worker dependency wiring: role bindings take precedence over the legacy settings client."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import AIConnection, RoleBinding, Setting
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.worker.main import _job_deps
from arxiv_scrubber.worker.registry import Deps

STAMP = "2026-01-01T00:00:00Z"


def _session(tmp_path: Path, *, bound: bool) -> Session:
    run_migrations(AppConfig(data_dir=tmp_path))
    session = session_factory(make_engine(tmp_path / DATABASE_FILENAME))()
    session.add(
        Setting(
            id=1,
            daily_budget_micros=100,
            provider_base_url="https://provider.example/v1",
            provider_api_key="legacy-key",
            model_screen="legacy-model",
            model_analyse="legacy-model",
            top_n=40,
            analysis_threshold=70,
            embedding_model="embed",
            profile_revision=0,
            updated_at=STAMP,
        )
    )
    if bound:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="openai",
                label="Judge",
                base_url=None,
                api_key="k",
                cost_class="priced",
                status="working",
                last_error=None,
                tested_at=None,
                created_at=STAMP,
            )
        )
        session.flush()
        session.add(RoleBinding(role="judging", connection_id=1, model="m", evaluated=1))
    session.commit()
    return session


def _deps() -> Deps:
    return Deps(arxiv=None, llm=None, embedder=None, clock=lambda: datetime(2026, 1, 1, tzinfo=UTC))


def test_legacy_client_is_used_only_while_no_role_is_bound(tmp_path: Path) -> None:
    with _session(tmp_path, bound=False) as session:
        assert _job_deps(_deps(), session).llm is not None


def test_bound_roles_win_over_the_legacy_client(tmp_path: Path) -> None:
    with _session(tmp_path, bound=True) as session:
        assert _job_deps(_deps(), session).llm is None
