"""Resolve each model stage through its saved role binding."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from typing import NamedTuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.cli import CliChat
from arxiv_scrubber.adapters.llm.client import ChatModel, OpenAICompatibleChat
from arxiv_scrubber.adapters.llm.presets import PRESETS, codex_subscription_enabled
from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    DraftConsent,
    RoleBackup,
    RoleBinding,
    RoleSwitch,
    Setting,
)
from arxiv_scrubber.cli_runner.client import CliRunnerClient


class ModelRoleUnavailable(RuntimeError):
    """Raised before work starts when a role has no connection that can serve it."""

    def __init__(self, role: str, message: str | None = None) -> None:
        super().__init__(
            message or f"The {role} model role has no working connection. Configure it on the Connections page."
        )
        self.role = role


class ModelSelection(NamedTuple):
    """The model port, its selected name, and the connection to record in the ledger."""

    llm: ChatModel
    model: str
    connection: AIConnection


_STAGE_ROLES = {"extract": "reading", "screen": "judging", "judge": "judging", "answer": "answering"}


def role_for(stage: str) -> str:
    """Return the role selected by a model-call stage."""
    if stage == "analyse":
        return "judging_analysis"
    try:
        return _STAGE_ROLES[stage]
    except KeyError as error:
        raise ValueError(f"unknown model stage: {stage}") from error


def binding_for(session: Session, stage: str) -> tuple[str, RoleBinding | None]:
    """Return the role a stage resolves to and its saved binding, if any.

    Analysis keeps its migrated ``judging_analysis`` override when present; all other analysis work falls back to
    the judging role. Paper questions use their ``answering`` binding when present, otherwise the reading role
    with its binding and backups (ADR-0035); with neither bound the role stays ``answering``.
    """
    role = role_for(stage)
    binding = session.get(RoleBinding, role)
    if binding is None and role == "judging_analysis":
        role = "judging"
        binding = session.get(RoleBinding, role)
    if binding is None and role == "answering":
        reading = session.get(RoleBinding, "reading")
        if reading is not None:
            role, binding = "reading", reading
    return role, binding


def model_for(
    session: Session, stage: str, *, client: httpx.Client | None = None, draft_id: int | None = None
) -> ModelSelection:
    """Build the chat model for a stage's working bound connection.

    The connection is returned so every call can carry its cost class and identifier into the spend ledger.
    """
    role, binding = binding_for(session, stage)
    if binding is None:
        raise ModelRoleUnavailable(role)
    candidates = [(binding.connection_id, binding.model, True)]
    candidates.extend(
        (backup.connection_id, backup.model, bool(backup.allow_paid))
        for backup in session.scalars(select(RoleBackup).where(RoleBackup.role == role).order_by(RoleBackup.position))
    )
    selected: tuple[AIConnection, str] | None = None
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for connection_id, model, allow_paid in candidates:
        connection = session.get(AIConnection, connection_id)
        if connection is None or connection.status != "working":
            continue
        if connection.unavailable_until is not None and connection.unavailable_until > now:
            continue
        if not allow_paid and connection.cost_class not in {"free", "subscription"}:
            continue
        if draft_id is not None and session.get(DraftConsent, (draft_id, connection.id)) is None:
            continue
        selected = connection, model
        break
    if selected is None:
        raise ModelRoleUnavailable(role)
    connection, selected_model = selected
    if connection.kind == "cli":
        if not codex_subscription_enabled():
            raise ModelRoleUnavailable(
                role,
                "The ChatGPT subscription profile is disabled. "
                "Set ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION=1 to enable it.",
            )
        return ModelSelection(CliChat(CliRunnerClient()), selected_model, connection)
    if connection.kind != "api":
        raise ModelRoleUnavailable(role)
    preset = PRESETS.get(connection.preset)
    base_url = (preset.base_url if preset is not None else None) or connection.base_url
    if not base_url or not connection.api_key:
        raise ModelRoleUnavailable(role)
    return ModelSelection(
        OpenAICompatibleChat(base_url, connection.api_key, client=client, preset=preset), selected_model, connection
    )


def switch_after_refusal(
    session: Session, stage: str, connection_id: int, reason: str, *, draft_id: int | None = None
) -> ModelSelection | None:
    """Mark a connection unavailable, record the switch, and select the next eligible entry."""
    role, _ = binding_for(session, stage)
    connection = session.get(AIConnection, connection_id)
    if connection is None:
        return None
    if reason == "signed_out":
        connection.unavailable_until = "9999-12-31T00:00:00Z"
    else:
        settings = session.get(Setting, 1)
        try:
            zone = ZoneInfo(settings.time_zone if settings is not None else "UTC")
        except (ZoneInfoNotFoundError, ValueError):
            zone = ZoneInfo("UTC")
        now = datetime.now(UTC).astimezone(zone)
        next_midnight = datetime.combine(now.date() + timedelta(days=1), time.min, tzinfo=zone)
        connection.unavailable_until = next_midnight.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    session.flush()
    try:
        selected = model_for(session, stage, draft_id=draft_id)
    except ModelRoleUnavailable:
        selected = None
    cutoff = (datetime.now(UTC) - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    session.execute(delete(RoleSwitch).where(RoleSwitch.at < cutoff))
    session.add(
        RoleSwitch(
            role=role,
            from_connection_id=connection_id,
            to_connection_id=selected.connection.id if selected is not None else None,
            reason=reason,
            at=utcnow_iso(),
        )
    )
    session.commit()
    return selected
