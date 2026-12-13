"""Role-bound model construction."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.llm.cli import CliChat
from arxiv_scrubber.adapters.llm.factory import (
    ModelRoleUnavailable,
    binding_for,
    model_for,
    role_for,
    switch_after_refusal,
)
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import AIConnection, RoleBackup, RoleBinding, RoleSwitch, Setting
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


def test_model_for_uses_the_first_eligible_backup(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        primary = session.get(AIConnection, 2)
        assert primary is not None
        primary.unavailable_until = "9999-12-31T00:00:00Z"
        session.add(
            AIConnection(
                id=3,
                kind="api",
                preset="openai",
                label="Backup",
                base_url=None,
                api_key="backup-key",
                cost_class="free",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        session.add(RoleBackup(role="judging", position=1, connection_id=3, model="backup-model", allow_paid=0))
    with sessions() as session:
        _, model, connection = model_for(session, "screen")

    assert (model, connection.id) == ("backup-model", 3)


def test_model_for_skips_a_paid_backup_without_opt_in(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        primary = session.get(AIConnection, 2)
        assert primary is not None
        primary.status = "failing"
        session.add(
            AIConnection(
                id=3,
                kind="api",
                preset="openai",
                label="Paid backup",
                base_url=None,
                api_key="backup-key",
                cost_class="priced",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        session.add(RoleBackup(role="judging", position=1, connection_id=3, model="backup-model", allow_paid=0))
    with sessions() as session, pytest.raises(ModelRoleUnavailable):
        model_for(session, "screen")


def test_model_for_skips_an_unclassified_backup_without_opt_in(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        primary = session.get(AIConnection, 2)
        assert primary is not None
        primary.status = "failing"
        session.add(
            AIConnection(
                id=3,
                kind="api",
                preset="openai",
                label="Unclassified backup",
                base_url=None,
                api_key="backup-key",
                cost_class=None,
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        session.add(RoleBackup(role="judging", position=1, connection_id=3, model="backup-model", allow_paid=0))
    with sessions() as session, pytest.raises(ModelRoleUnavailable):
        model_for(session, "screen")


def test_model_for_requires_draft_consent_for_every_chain_entry(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        primary = session.get(AIConnection, 1)
        assert primary is not None
        primary.unavailable_until = "9999-12-31T00:00:00Z"
        session.add(
            AIConnection(
                id=3,
                kind="api",
                preset="openai",
                label="Backup",
                base_url=None,
                api_key="backup-key",
                cost_class="free",
                status="working",
                last_error=None,
                tested_at=None,
                created_at="2026-01-01T00:00:00Z",
            )
        )
        session.add(RoleBackup(role="reading", position=1, connection_id=3, model="backup-model", allow_paid=0))
    with sessions() as session, pytest.raises(ModelRoleUnavailable):
        model_for(session, "extract", draft_id=99)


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


def _backup(session: Session, role: str = "judging") -> AIConnection:
    backup = AIConnection(
        id=3,
        kind="api",
        preset="openai",
        label="Backup",
        base_url=None,
        api_key="backup-key",
        cost_class="free",
        status="working",
        last_error=None,
        tested_at=None,
        created_at="2026-01-01T00:00:00Z",
    )
    session.add_all([backup, RoleBackup(role=role, position=1, connection_id=3, model="backup-model", allow_paid=0)])
    return backup


def test_switch_after_quota_uses_the_backup_records_resolved_role_and_trims_history(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.get(Setting, 1).time_zone = "Asia/Tokyo"  # type: ignore[union-attr]
        session.delete(session.get(RoleBinding, "judging_analysis"))  # type: ignore[arg-type]
        _backup(session)
        session.add(
            RoleSwitch(
                role="judging", from_connection_id=2, to_connection_id=None, reason="quota", at="2000-01-01T00:00:00Z"
            )
        )
    with sessions() as session:
        selected = switch_after_refusal(session, "analyse", 2, "quota")
        primary = session.get(AIConnection, 2)
        switches = list(session.query(RoleSwitch).order_by(RoleSwitch.id))

    assert selected is not None and (selected.model, selected.connection.id) == ("backup-model", 3)
    assert primary is not None and primary.unavailable_until is not None
    unavailable = datetime.strptime(primary.unavailable_until, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    local = unavailable.astimezone(ZoneInfo("Asia/Tokyo"))
    assert (local.hour, local.minute, local.second) == (0, 0, 0)
    assert local.date() == datetime.now(UTC).astimezone(ZoneInfo("Asia/Tokyo")).date() + timedelta(days=1)
    assert [(item.role, item.from_connection_id, item.to_connection_id, item.reason) for item in switches] == [
        ("judging", 2, 3, "quota")
    ]


def test_switch_after_sign_in_expiry_marks_the_primary_indefinitely(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _backup(session)
    with sessions() as session:
        selected = switch_after_refusal(session, "screen", 2, "signed_out")
        primary = session.get(AIConnection, 2)
        switch = session.query(RoleSwitch).one()

    assert selected is not None and selected.connection.id == 3
    assert primary is not None and primary.unavailable_until == "9999-12-31T00:00:00Z"
    assert (switch.role, switch.to_connection_id, switch.reason) == ("judging", 3, "signed_out")


def test_switch_after_refusal_records_an_exhausted_chain(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        assert switch_after_refusal(session, "screen", 2, "quota") is None
        primary = session.get(AIConnection, 2)
        switch = session.query(RoleSwitch).one()

    assert primary is not None and primary.unavailable_until is not None
    assert (switch.role, switch.from_connection_id, switch.to_connection_id, switch.reason) == (
        "judging",
        2,
        None,
        "quota",
    )


def test_answer_stage_resolves_to_the_answering_role_and_binding(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.add(RoleBinding(role="answering", connection_id=2, model="answer-model", evaluated=0))
    with sessions() as session:
        assert (binding_for(session, "answer")[0], role_for("answer")) == ("answering", "answering")
        _, selected, connection = model_for(session, "answer")

    assert (selected, connection.id) == ("answer-model", 2)


def test_unbound_answering_uses_the_reading_binding_and_backups(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        role, binding = binding_for(session, "answer")
        _, selected, connection = model_for(session, "answer")
    assert (role, binding is not None and binding.model) == ("reading", "reader-model")
    assert (selected, connection.id) == ("reader-model", 1)

    with sessions.begin() as session:
        reader = session.get(AIConnection, 1)
        assert reader is not None
        reader.unavailable_until = "9999-12-31T00:00:00Z"
        _backup(session)
        session.add(RoleBackup(role="reading", position=1, connection_id=3, model="reading-backup", allow_paid=0))
    with sessions() as session:
        _, selected, connection = model_for(session, "answer")
    assert (selected, connection.id) == ("reading-backup", 3)


def test_binding_answering_wins_over_reading_from_the_next_question(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions() as session:
        assert model_for(session, "answer").connection.id == 1
    with sessions.begin() as session:
        session.add(RoleBinding(role="answering", connection_id=2, model="answer-model", evaluated=0))
    with sessions() as session:
        _, selected, connection = model_for(session, "answer")

    assert (selected, connection.id) == ("answer-model", 2)


def test_bound_answering_with_no_working_connection_does_not_fall_back_to_reading(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.add(RoleBinding(role="answering", connection_id=2, model="answer-model", evaluated=0))
        session.get(AIConnection, 2).status = "failing"  # type: ignore[union-attr]
    with sessions() as session, pytest.raises(ModelRoleUnavailable) as raised:
        model_for(session, "answer")

    assert raised.value.role == "answering"


def test_unbound_answering_with_unusable_reading_is_unavailable(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.get(AIConnection, 1).status = "failing"  # type: ignore[union-attr]
    with sessions() as session, pytest.raises(ModelRoleUnavailable):
        model_for(session, "answer")

    with sessions.begin() as session:
        session.delete(session.get(RoleBinding, "reading"))  # type: ignore[arg-type]
    with sessions() as session, pytest.raises(ModelRoleUnavailable) as raised:
        model_for(session, "answer")
    assert raised.value.role == "answering"
