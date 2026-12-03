"""Resolve each model stage through its saved role binding."""

from __future__ import annotations

from typing import NamedTuple

import httpx
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.cli import CliChat
from arxiv_scrubber.adapters.llm.client import ChatModel, OpenAICompatibleChat
from arxiv_scrubber.adapters.llm.presets import PRESETS, codex_subscription_enabled
from arxiv_scrubber.adapters.store.models import AIConnection, RoleBinding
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


_STAGE_ROLES = {"extract": "reading", "screen": "judging", "judge": "judging"}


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
    the judging role.
    """
    role = role_for(stage)
    binding = session.get(RoleBinding, role)
    if binding is None and role == "judging_analysis":
        role = "judging"
        binding = session.get(RoleBinding, role)
    return role, binding


def model_for(session: Session, stage: str, *, client: httpx.Client | None = None) -> ModelSelection:
    """Build the chat model for a stage's working bound connection.

    The connection is returned so every call can carry its cost class and identifier into the spend ledger.
    """
    role, binding = binding_for(session, stage)
    if binding is None:
        raise ModelRoleUnavailable(role)
    connection = session.get(AIConnection, binding.connection_id)
    if connection is None or connection.status != "working":
        raise ModelRoleUnavailable(role)
    if connection.kind == "cli":
        if not codex_subscription_enabled():
            raise ModelRoleUnavailable(
                role,
                "The ChatGPT subscription profile is disabled. "
                "Set ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION=1 to enable it.",
            )
        return ModelSelection(CliChat(CliRunnerClient()), binding.model, connection)
    if connection.kind != "api":
        raise ModelRoleUnavailable(role)
    preset = PRESETS.get(connection.preset)
    base_url = (preset.base_url if preset is not None else None) or connection.base_url
    if not base_url or not connection.api_key:
        raise ModelRoleUnavailable(role)
    return ModelSelection(
        OpenAICompatibleChat(base_url, connection.api_key, client=client, preset=preset), binding.model, connection
    )
