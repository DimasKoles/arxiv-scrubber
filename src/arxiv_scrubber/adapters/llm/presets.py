"""Provider presets: every option the Researcher can pick for an API connection (ADR-0017)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from arxiv_scrubber.config import DEFAULT_MODEL_EXTRACT, DEFAULT_MODEL_SCREEN

PriceTable = dict[str, tuple[Decimal, Decimal]]


@dataclass(frozen=True)
class Preset:
    """One guided option. Text fields are keys the page translates, never prose."""

    key: str
    # None for ``compatible``, whose address the Researcher types.
    base_url: str | None
    key_page_url: str | None
    steps_key: str
    # ``provider``: the provider's model list reports prices. ``table``: the preset ships ``prices``.
    price_source: Literal["provider", "table"]
    reading_model: str | None
    reading_evaluated: bool
    judging_model: str | None
    judging_evaluated: bool
    data_policy_key: str
    limits_key: str
    # Per-token (prompt, completion) prices of a ``table`` preset; the page shows ``prices_date``.
    prices: PriceTable = field(default_factory=dict)
    # Ordered fallbacks for table-priced presets. An empty tuple retains the fixed default behaviour.
    reading_candidates: tuple[str, ...] = ()
    judging_candidates: tuple[str, ...] = ()
    prices_date: str | None = None
    # The provider's documented free requests per day, when it is a fixed number; ``None`` when it varies.
    free_daily_requests: int | None = None

    def __post_init__(self) -> None:
        """Keep table-priced fallback choices safe to call without provider prices."""
        candidates = (*self.reading_candidates, *self.judging_candidates)
        if self.price_source == "table" and any(model not in self.prices for model in candidates):
            raise ValueError("table-priced preset candidates must have a price")
        if self.reading_candidates and self.reading_model != self.reading_candidates[0]:
            raise ValueError("reading_model must be the first reading candidate")
        if self.judging_candidates and self.judging_model != self.judging_candidates[0]:
            raise ValueError("judging_model must be the first judging candidate")


def _per_million(prompt: str, completion: str) -> tuple[Decimal, Decimal]:
    return Decimal(prompt) / 1_000_000, Decimal(completion) / 1_000_000


PRESETS: dict[str, Preset] = {
    preset.key: preset
    for preset in (
        Preset(
            key="openrouter",
            base_url="https://openrouter.ai/api/v1",
            key_page_url="https://openrouter.ai/settings/keys",
            steps_key="connection.steps.openrouter",
            price_source="provider",
            reading_model=DEFAULT_MODEL_EXTRACT,
            reading_evaluated=True,
            judging_model=DEFAULT_MODEL_SCREEN,
            judging_evaluated=True,
            data_policy_key="connection.policy.openrouter",
            limits_key="connection.limits.openrouter",
        ),
        Preset(
            key="openrouter_free",
            base_url="https://openrouter.ai/api/v1",
            key_page_url="https://openrouter.ai/settings/keys",
            steps_key="connection.steps.openrouter_free",
            price_source="provider",
            reading_model="openrouter/free",
            reading_evaluated=False,
            judging_model="openrouter/free",
            judging_evaluated=False,
            data_policy_key="connection.policy.openrouter_free",
            limits_key="connection.limits.openrouter_free",
            free_daily_requests=50,
        ),
        Preset(
            key="openai",
            base_url="https://api.openai.com/v1",
            key_page_url="https://platform.openai.com/api-keys",
            steps_key="connection.steps.openai",
            price_source="table",
            reading_model="gpt-5-mini",
            reading_evaluated=False,
            judging_model="gpt-6.1-terra",
            judging_evaluated=True,
            data_policy_key="connection.policy.openai",
            limits_key="connection.limits.openai",
            prices={
                "gpt-5-mini": _per_million("0.25", "2.00"),
                "gpt-6.1-terra": _per_million("2.50", "10.00"),
            },
            prices_date="2026-11-30",
        ),
        Preset(
            key="anthropic",
            base_url="https://api.anthropic.com/v1",
            key_page_url="https://console.anthropic.com/settings/keys",
            steps_key="connection.steps.anthropic",
            price_source="table",
            reading_model="claude-haiku-5-5",
            reading_evaluated=True,
            judging_model="claude-opus-5-5",
            judging_evaluated=False,
            data_policy_key="connection.policy.anthropic",
            limits_key="connection.limits.anthropic",
            prices={
                "claude-haiku-5-5": _per_million("1.00", "5.00"),
                "claude-opus-5-5": _per_million("5.00", "25.00"),
            },
            prices_date="2026-11-30",
        ),
        # Google's key never reports a price, and the same key starts charging once billing is turned on for its
        # project, so even the free key is priced from this table and counted as a safety cap (ADR-0019).
        Preset(
            key="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            key_page_url="https://aistudio.google.com/apikey",
            steps_key="connection.steps.gemini",
            price_source="table",
            # Google closed gemini-2.5-flash to new keys (404); it stays priced for connections already bound to it.
            reading_model="gemini-3.8-flash",
            reading_evaluated=False,
            judging_model="gemini-3.8-flash",
            judging_evaluated=False,
            data_policy_key="connection.policy.gemini",
            limits_key="connection.limits.gemini",
            # 3.8 and 3.6 Flash are listed at their 2027-01-01 price (twice the December rate): a cap may overcount.
            prices={
                "gemini-2.5-flash": _per_million("0.30", "2.50"),
                "gemini-3.6-flash": _per_million("1.50", "7.50"),
                "gemini-3.8-flash": _per_million("1.50", "7.50"),
            },
            reading_candidates=("gemini-3.8-flash", "gemini-3.6-flash", "gemini-2.5-flash"),
            judging_candidates=("gemini-3.8-flash", "gemini-3.6-flash", "gemini-2.5-flash"),
            prices_date="2026-12-14",
        ),
        Preset(
            key="codex_chatgpt",
            base_url=None,
            key_page_url=None,
            steps_key="connection.steps.codex_chatgpt",
            price_source="provider",
            reading_model="gpt-5.6-terra",
            reading_evaluated=False,
            judging_model="gpt-5.6-terra",
            judging_evaluated=False,
            data_policy_key="connection.policy.codex_chatgpt",
            limits_key="connection.limits.codex_chatgpt",
        ),
        Preset(
            key="compatible",
            base_url=None,
            key_page_url=None,
            steps_key="connection.steps.compatible",
            price_source="provider",
            reading_model=None,
            reading_evaluated=False,
            judging_model=None,
            judging_evaluated=False,
            data_policy_key="connection.policy.compatible",
            limits_key="connection.limits.compatible",
        ),
    )
}


def codex_subscription_enabled() -> bool:
    """Return whether the experimental ChatGPT subscription profile is enabled."""
    return os.environ.get("ARXIV_SCRUBBER_ENABLE_CODEX_SUBSCRIPTION") == "1"


def offered_presets() -> dict[str, Preset]:
    """Return the presets available for creating new connections.

    ``PRESETS`` remains the complete registry so existing saved connections can still be
    displayed and diagnosed after the experimental profile is disabled.
    """
    if codex_subscription_enabled():
        return PRESETS
    return {key: preset for key, preset in PRESETS.items() if key != "codex_chatgpt"}
