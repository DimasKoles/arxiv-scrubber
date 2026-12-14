"""Preset table, limit detection and model-list tests for the OpenAI-compatible adapter."""

from __future__ import annotations

import httpx
import pytest
from pydantic import BaseModel

from arxiv_scrubber.adapters.llm.client import LimitReached, OpenAICompatibleChat, ProviderUnavailable
from arxiv_scrubber.adapters.llm.presets import PRESETS, offered_presets
from arxiv_scrubber.config import DEFAULT_MODEL_EXTRACT, DEFAULT_MODEL_SCREEN

RAW_BODY = "secret-provider-text-and-key-sk-123"


class Reply(BaseModel):
    answer: str


def _chat(
    handler: httpx.MockTransport, *, preset: str | None = None, base_url: str = "https://provider.test/v1"
) -> OpenAICompatibleChat:
    return OpenAICompatibleChat(
        base_url,
        "sk-123",
        client=httpx.Client(transport=handler),
        sleep=lambda _: None,
        preset=PRESETS[preset] if preset else None,
    )


def _call(chat: OpenAICompatibleChat) -> None:
    chat.complete_json(model="m", system="s", user="u", schema=Reply, max_tokens=5)


def test_every_option_is_a_preset_with_its_guidance() -> None:
    assert set(PRESETS) == {
        "openrouter",
        "openrouter_free",
        "openai",
        "anthropic",
        "gemini",
        "compatible",
        "codex_chatgpt",
    }
    assert PRESETS["openrouter_free"].reading_model == "openrouter/free"
    assert PRESETS["compatible"].base_url is None
    gemini = PRESETS["gemini"]
    # Google closed gemini-2.5-flash to new keys (404 "no longer available to new users"), so a new key gets 3.8.
    assert (gemini.reading_model, gemini.judging_model) == ("gemini-3.8-flash", "gemini-3.8-flash")
    assert gemini.reading_model in gemini.prices and gemini.judging_model in gemini.prices
    assert (
        gemini.reading_candidates
        == gemini.judging_candidates
        == (
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-2.5-flash",
        )
    )
    codex = PRESETS["codex_chatgpt"]
    assert (codex.reading_model, codex.judging_model) == ("gpt-5.6-terra", "gpt-5.6-terra")
    assert not codex.reading_evaluated and not codex.judging_evaluated
    for preset in PRESETS.values():
        assert preset.steps_key and preset.data_policy_key and preset.limits_key
        if preset.price_source == "table":
            assert preset.prices_date is not None
            assert preset.reading_model in preset.prices and preset.judging_model in preset.prices
            assert all(model in preset.prices for model in (*preset.reading_candidates, *preset.judging_candidates))


def test_codex_subscription_is_not_offered_without_the_experimental_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION", raising=False)

    assert "codex_chatgpt" not in offered_presets()

    monkeypatch.setenv("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION", "1")
    assert "codex_chatgpt" in offered_presets()


def test_openrouter_defaults_are_the_evaluated_models() -> None:
    preset = PRESETS["openrouter"]
    assert (preset.reading_model, preset.reading_evaluated) == (DEFAULT_MODEL_EXTRACT, True)
    assert (preset.judging_model, preset.judging_evaluated) == (DEFAULT_MODEL_SCREEN, True)
    assert not PRESETS["gemini"].judging_evaluated


def test_gemini_is_priced_from_its_table_without_asking_the_provider() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("a table preset must not fetch prices")

    chat = _chat(httpx.MockTransport(handler), preset="gemini")

    assert chat.estimate_micros(model="gemini-2.5-flash", prompt_chars=4000, max_tokens=1000) == 2800
    assert chat.estimate_micros(model="gemini-9-unknown", prompt_chars=4, max_tokens=1) is None


@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (402, "Payment Required", "credit"),
        (429, '{"error":{"code":"insufficient_quota"}}', "credit"),
        (400, '{"error":{"message":"Your credit balance is too low"}}', "credit"),
        (429, '{"error":{"status":"RESOURCE_EXHAUSTED","message":"You exceeded your daily quota"}}', "quota"),
        (429, "Rate limit exceeded: free-models-per-day", "quota"),
    ],
)
def test_quota_and_payment_replies_raise_limit_reached_without_retry_or_raw_text(
    status: int, body: str, reason: str
) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(status, text=f"{body} {RAW_BODY}")

    with pytest.raises(LimitReached) as error:
        _call(_chat(httpx.MockTransport(handler)))

    assert error.value.reason == reason
    assert error.value.never_billed
    assert RAW_BODY not in str(error.value) and "sk-123" not in str(error.value)
    assert len(calls) == 1


def test_plain_rate_limit_stays_provider_unavailable_after_retries() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(429, text="Too many requests")

    with pytest.raises(ProviderUnavailable) as error:
        _call(_chat(httpx.MockTransport(handler)))

    assert not isinstance(error.value, LimitReached)
    assert error.value.status_code == 429
    assert len(calls) == 3


def test_daily_quota_pauses_even_when_the_provider_includes_a_retry_hint() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(
            429,
            headers={"Retry-After": "4"},
            text="Rate limit exceeded: free-models-per-day",
        )

    with pytest.raises(LimitReached):
        _call(_chat(httpx.MockTransport(handler)))

    assert len(calls) == 1


def test_list_models_strips_the_models_prefix() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash"}, {"id": "other"}, {"x": 1}]})

    assert _chat(httpx.MockTransport(handler)).list_models() == ["gemini-2.5-flash", "other"]
