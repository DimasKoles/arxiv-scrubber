"""Safe, cached model choices for the connections page."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import httpx

from arxiv_scrubber.adapters.llm.presets import PRESETS, Preset

_OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
_CATALOG_TTL_SECONDS = 24 * 60 * 60
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}\Z")


@dataclass(frozen=True)
class ModelChoice:
    """A model identifier and display-only data from a provider catalogue."""

    id: str
    name: str
    description: str
    prompt_price: Decimal | None
    completion_price: Decimal | None


_openrouter_cache: tuple[float, list[ModelChoice]] | None = None
_cache_lock = threading.Lock()


def valid_model_id(value: str) -> bool:
    """Accept provider identifiers, but not control characters or markup-shaped input."""
    return bool(_MODEL_ID.fullmatch(value))


def choices_for_preset(
    preset_key: str, *, client: httpx.Client | None = None, listed_ids: list[str] | None = None
) -> list[ModelChoice]:
    """Return selectable models, using the public OpenRouter catalogue when available.

    The public endpoint deliberately receives no connection key.  A supplied client is a
    recorded test client and is not cached, so tests never need the network.
    """
    preset = PRESETS[preset_key]
    if preset_key == "openrouter":
        choices = _openrouter_choices(client)
        if choices:
            return choices
    return _preset_choices(preset, listed_ids)


def _preset_choices(preset: Preset, listed_ids: list[str] | None = None) -> list[ModelChoice]:
    if preset.price_source == "table":
        ids = tuple(model for model in preset.prices if listed_ids is None or model in listed_ids)
        recommended = tuple(value for value in (preset.reading_model, preset.judging_model) if value in ids)
        ids = tuple(dict.fromkeys((*recommended, *ids)))
    else:
        ids = tuple(dict.fromkeys(value for value in (preset.reading_model, preset.judging_model) if value))
    return [
        ModelChoice(model_id, model_id, "", *preset.prices.get(model_id, (None, None)))
        for model_id in ids
        if valid_model_id(model_id)
    ]


def _openrouter_choices(client: httpx.Client | None) -> list[ModelChoice]:
    global _openrouter_cache
    if client is None:
        with _cache_lock:
            if _openrouter_cache is not None and time.monotonic() - _openrouter_cache[0] < _CATALOG_TTL_SECONDS:
                return _openrouter_cache[1]
        choices = _fetch_openrouter(None)
        if choices:
            with _cache_lock:
                _openrouter_cache = (time.monotonic(), choices)
        return choices
    return _fetch_openrouter(client)


def _fetch_openrouter(client: httpx.Client | None) -> list[ModelChoice]:
    owned = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        response = http.get(_OPENROUTER_MODELS_URL)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return []
    finally:
        if owned:
            http.close()
    raw_models = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(raw_models, list):
        return []
    choices: list[ModelChoice] = []
    for raw in raw_models:
        choice = _choice(raw)
        if choice is not None:
            choices.append(choice)
    return sorted(choices, key=lambda choice: (choice.name.casefold(), choice.id))


def _choice(raw: object) -> ModelChoice | None:
    if not isinstance(raw, dict):
        return None
    model_id, name, description = raw.get("id"), raw.get("name"), raw.get("description")
    architecture = raw.get("architecture")
    if not isinstance(model_id, str) or not valid_model_id(model_id):
        return None
    if not isinstance(name, str):
        name = model_id
    if not isinstance(description, str):
        description = ""
    # The public catalogue lists non-chat (embedding, image and audio) endpoints too.
    if not isinstance(architecture, dict):
        return None
    inputs, outputs = architecture.get("input_modalities"), architecture.get("output_modalities")
    if not (isinstance(inputs, list) and isinstance(outputs, list) and "text" in inputs and "text" in outputs):
        return None
    pricing = raw.get("pricing")
    prompt = _price(pricing.get("prompt")) if isinstance(pricing, dict) else None
    completion = _price(pricing.get("completion")) if isinstance(pricing, dict) else None
    if prompt is None or completion is None:
        return None
    return ModelChoice(model_id, name, description, prompt, completion)


def _price(value: object) -> Decimal | None:
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return price if price.is_finite() and price >= 0 else None
