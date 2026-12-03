"""Role-bound model construction."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.llm.cli import CliChat
from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, model_for
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import AIConnection, RoleBinding, Setting
from arxiv_scrubber.config import AppConfig


def _sessions(tmp_path: Path) -> sessionmaker[Session]:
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
            )
        )
        session.add_all(
            [
                AIConnection(
                    id=1,
                    kind="api",
                    preset="openai",
                    label="Reader",
                    base_url=None,
                    api_key="reader-key",
                    cost_class="priced",
                    status="working",
                    last_error=None,
                    tested_at=None,
                    created_at="2026-01-01T00:00:00Z",
                ),
                AIConnection(
                    id=2,
                    kind="api",
                    preset="openai",
                    label="Judge",
                    base_url=None,
                    api_key="judge-key",
                    cost_class="priced",
                    status="working",
                    last_error=None,
                    tested_at=None,
                    created_at="2026-01-01T00:00:00Z",
                ),
                RoleBinding(role="reading", connection_id=1, model="reader-model", evaluated=1),
                RoleBinding(role="judging", connection_id=2, model="judge-model", evaluated=1),
                RoleBinding(role="judging_analysis", connection_id=2, model="analysis-model", evaluated=1),
            ]
        )
    return sessions


@pytest.mark.parametrize(
    ("stage", "model", "connection_id"),
    [
        ("extract", "reader-model", 1),
        ("screen", "judge-model", 2),
        ("judge", "judge-model", 2),
        ("analyse", "analysis-model", 2),
    ],
)
def test_model_for_uses_the_stage_role_and_analysis_override(
    tmp_path: Path, stage: str, model: str, connection_id: int
) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        _, selected, connection = model_for(session, stage)

    assert (selected, connection.id) == (model, connection_id)


def test_model_for_analysis_falls_back_to_judging(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.delete(session.get(RoleBinding, "judging_analysis"))
    with sessions() as session:
        _, selected, connection = model_for(session, "analyse")

    assert (selected, connection.id) == ("judge-model", 2)


def test_model_for_refuses_a_missing_or_non_working_role(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.get(AIConnection, 2).status = "failing"  # type: ignore[union-attr]
    with sessions() as session, pytest.raises(ModelRoleUnavailable, match="judging"):
        model_for(session, "screen")


def test_model_for_refuses_cli_connections_when_the_subscription_flag_is_off(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        connection = session.get(AIConnection, 1)
        assert connection is not None
        connection.kind, connection.preset, connection.status = "cli", "codex_chatgpt", "working"
    with sessions() as session, pytest.raises(ModelRoleUnavailable, match="subscription profile is disabled"):
        model_for(session, "extract")


def test_model_for_builds_the_cli_adapter_for_a_working_subscription_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION", "1")
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        connection = session.get(AIConnection, 1)
        assert connection is not None
        connection.kind, connection.preset, connection.status = "cli", "codex_chatgpt", "working"
    with sessions() as session:
        llm, model, connection = model_for(session, "extract")

    assert isinstance(llm, CliChat)
    assert (model, connection.kind) == ("reader-model", "cli")
