"""Recorded cli-runner contract tests; no test invokes the real Codex CLI."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from arxiv_scrubber.adapters.llm.cli import CliChat, CliModelUnavailable
from arxiv_scrubber.adapters.llm.client import LimitReached, ModelOutputInvalid, SignInExpired
from arxiv_scrubber.cli_runner.client import RunnerError


class Reply(BaseModel):
    answer: str


class RecordedRunner:
    def __init__(self, reply: str | RunnerError) -> None:
        self.reply = reply
        self.models: list[str] = []

    def run(self, *, model: str, system: str, user: str, schema: dict[str, object]) -> str:
        self.models.append(model)
        if isinstance(self.reply, RunnerError):
            raise self.reply
        return self.reply


def _complete(runner: RecordedRunner) -> object:
    return CliChat(runner).complete_json(
        model="gpt-5.6-terra", system="system", user="user", schema=Reply, max_tokens=32
    )


def test_cli_chat_validates_a_recorded_runner_reply_and_binds_the_model() -> None:
    answer, usage = _complete(RecordedRunner('{"answer":"yes"}'))

    assert answer == Reply(answer="yes")
    assert usage.cost_micros == 0


@pytest.mark.parametrize("reply", ["not json", '{"answer": 3}', "sk-secret-token-value-that-must-not-pass"])
def test_cli_chat_rejects_invalid_or_token_shaped_replies(reply: str) -> None:
    with pytest.raises(ModelOutputInvalid):
        _complete(RecordedRunner(reply))


def test_cli_chat_discards_a_token_shaped_reply_before_any_repair_can_use_it() -> None:
    token = "sk-secret-token-value-that-must-not-pass"  # noqa: S105 - untrusted model reply fixture

    with pytest.raises(ModelOutputInvalid) as captured:
        _complete(RecordedRunner(token))

    assert captured.value.raw_reply == ""


@pytest.mark.parametrize(
    ("error", "expected"),
    [(RunnerError("limit"), LimitReached), (RunnerError("signed_out"), SignInExpired)],
)
def test_cli_chat_maps_runner_limit_and_sign_in_errors(error: RunnerError, expected: type[Exception]) -> None:
    with pytest.raises(expected):
        _complete(RecordedRunner(error))


def test_cli_chat_keeps_the_redacted_cli_message_for_an_unavailable_model() -> None:
    with pytest.raises(CliModelUnavailable, match="not available"):
        _complete(RecordedRunner(RunnerError("model_unavailable", "model gpt-5.6-terra is not available")))
