"""ChatModel adapter backed by the isolated official Codex CLI."""

from __future__ import annotations

import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from arxiv_scrubber.adapters.llm.client import (
    LimitReached,
    ModelOutputInvalid,
    ProviderUnavailable,
    SignInExpired,
    Usage,
)
from arxiv_scrubber.cli_runner.client import CliRunnerClient, RunnerError

T = TypeVar("T", bound=BaseModel)
_TOKEN = re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|(?:Bearer|eyJ)[A-Za-z0-9._-]{16,})")


class CliModelUnavailable(ProviderUnavailable):
    """The CLI refused a model that the current ChatGPT plan does not include."""

    def __init__(self, message: str) -> None:
        super().__init__(message or "The selected Codex model is not available on this plan.", never_billed=True)


class CliChat:
    """Validate a runner reply exactly as the HTTP adapter validates a provider reply."""

    def __init__(self, runner: CliRunnerClient) -> None:
        self._runner = runner

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int:
        return 0

    def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int,
        repair_of: str | None = None,
    ) -> tuple[T, Usage]:
        if repair_of is not None:
            user = f"{user}\n\nReturn only JSON matching the schema.\n\nInvalid reply:\n{repair_of}"
        try:
            raw_reply = self._runner.run(model=model, system=system, user=user, schema=schema.model_json_schema())
        except RunnerError as error:
            if error.code == "limit":
                raise LimitReached("quota") from error
            if error.code == "signed_out":
                raise SignInExpired() from error
            if error.code == "model_unavailable":
                raise CliModelUnavailable(error.message) from error
            raise ProviderUnavailable("The Codex CLI runner is not available.", never_billed=True) from error
        usage = Usage(0, 0, 0)
        if _TOKEN.search(raw_reply):
            # ``paid_call`` may ask a model to repair a malformed reply. Never put a credential-shaped value into
            # that follow-up prompt or any exception object; an empty invalid reply is still rejected and repaired.
            raise ModelOutputInvalid(usage, "")
        try:
            return schema.model_validate_json(raw_reply), usage
        except (ValidationError, ValueError) as error:
            raise ModelOutputInvalid(usage, raw_reply) from error
