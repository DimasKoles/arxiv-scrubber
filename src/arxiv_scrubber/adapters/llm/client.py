"""OpenAI-compatible structured chat client."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol, TypeVar
from urllib.parse import urlparse, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ValidationError

from arxiv_scrubber.adapters.llm.presets import Preset

T = TypeVar("T", bound=BaseModel)
_PRICE_TTL = timedelta(hours=24)
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_MAX_RETRY_AFTER_SECONDS = 30.0
# Errors raised before any request bytes could reach the provider.
_NEVER_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_REPAIR_INSTRUCTION = "Return only JSON matching the schema."
_DEFAULT_TIMEOUT_SECONDS = 120.0
# Wording of provider errors that mean the account cannot pay, or a free allowance is used up. ``credit`` is
# checked first because "insufficient_quota" also contains "quota".
_CREDIT_WORDING = re.compile(
    r"insufficient[_ ]?(credit|quota|funds)|credit balance|out of credits?|more credits|billing|payment required", re.I
)
_DAILY_QUOTA_WORDING = re.compile(r"per[- ]day|daily|free-models", re.I)
_QUOTA_WORDING = re.compile(r"quota|resource_exhausted", re.I)
_SAFE_ERROR_REASON = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_RETRY_DELAY = re.compile(r"(?P<seconds>\d+(?:\.\d+)?)s$")


@dataclass(frozen=True)
class Usage:
    """Provider usage and the cost attributed to one request."""

    prompt_tokens: int
    completion_tokens: int
    # None means the cost is unknown; the spend ledger then settles at the reserved amount.
    cost_micros: int | None


class ModelOutputInvalid(Exception):
    """Raised when an otherwise successful response does not match its schema."""

    def __init__(self, usage: Usage, raw_reply: str, reason: str = "schema_mismatch") -> None:
        super().__init__("Model response did not match the required JSON schema.")
        self.usage = usage
        self.raw_reply = raw_reply
        # empty_reply, truncated (cut off at the token limit), not_json or schema_mismatch; safe to log.
        self.reason = reason


_CODE_FENCE = re.compile(r"\A\s*```[A-Za-z]*\s*\n(?P<body>.*?)\n?\s*```\s*\Z", re.DOTALL)


def parse_reply[T: BaseModel](schema: type[T], raw_reply: str, usage: Usage, *, truncated: bool = False) -> T:
    """Validate a model reply, tolerating a markdown code fence around the JSON.

    Raises ``ModelOutputInvalid`` with the reason code: ``empty_reply``, ``truncated``, ``not_json`` or
    ``schema_mismatch``. ``truncated`` is the provider's own report that the reply hit the token limit.
    """
    if not raw_reply.strip():
        raise ModelOutputInvalid(usage, "", "truncated" if truncated else "empty_reply")
    fenced = _CODE_FENCE.match(raw_reply)
    body = fenced.group("body") if fenced else raw_reply
    try:
        return schema.model_validate_json(body)
    except ValidationError as error:
        kinds = {str(detail["type"]) for detail in error.errors()}
        if "json_invalid" in kinds:
            reason = "truncated" if truncated else "not_json"
        else:
            reason = "schema_mismatch"
        raise ModelOutputInvalid(usage, raw_reply, reason) from error
    except ValueError as error:
        raise ModelOutputInvalid(usage, raw_reply, "not_json") from error


class PriceUnknown(Exception):
    """Raised before a call when its model has no safe cost estimate."""

    def __init__(self, model: str) -> None:
        super().__init__(f"No price known for model {model!r}.")
        self.model = model


class ProviderUnavailable(Exception):
    """A provider failure with response content and credentials removed.

    ``never_billed`` is true only when the request provably never reached the provider (a connect error) or
    the provider answered with a 4xx or 5xx status. Every other failure may have been billed.
    """

    def __init__(
        self, message: str, *, never_billed: bool = False, status_code: int | None = None, reason: str | None = None
    ) -> None:
        super().__init__(message)
        self.never_billed = never_billed
        self.status_code = status_code
        self.reason = reason


class LimitReached(ProviderUnavailable):
    """The provider refused a call because credit or a quota is used up; nothing was billed.

    ``reason`` is ``credit`` (no payable balance) or ``quota`` (a free or rate allowance is spent). The message
    is fixed: the provider's text is never kept.
    """

    def __init__(self, reason: str, *, status_code: int | None = None) -> None:
        super().__init__("Provider limit reached.", never_billed=True, status_code=status_code)
        self.reason = reason


class SignInExpired(ProviderUnavailable):
    """A subscription adapter's saved sign-in is no longer valid."""

    def __init__(self) -> None:
        super().__init__("Provider sign-in expired.", never_billed=True)


@dataclass
class _PriceCache:
    prices: dict[str, tuple[Decimal, Decimal]] = field(default_factory=dict)
    loaded_at: float | None = None

    def fresh(self) -> bool:
        return self.loaded_at is not None and time.monotonic() - self.loaded_at < _PRICE_TTL.total_seconds()


# Shared by every client for the same base URL so the 24 h price list outlives a single call. The API key
# is never part of the key or the value.
_PRICE_CACHES: dict[str, _PriceCache] = {}
_PRICE_CACHES_LOCK = threading.Lock()
_PRICE_WRITER: Callable[[str, dict[str, tuple[Decimal, Decimal]]], None] | None = None


def normalized_base_url(base_url: str) -> str:
    """Return a credential- and query-free provider endpoint key."""
    parsed = urlsplit(base_url)
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path.rstrip("/"), "", ""))


def set_price_writer(writer: Callable[[str, dict[str, tuple[Decimal, Decimal]]], None] | None) -> None:
    """Inject the process' durable price-list writer at application startup."""
    global _PRICE_WRITER
    _PRICE_WRITER = writer


def cached_price(base_url: str, model: str, preset: Preset | None = None) -> tuple[Decimal, Decimal] | None:
    """Return the (prompt, completion) price per token already known to this process; never asks the provider."""
    if preset is not None and preset.price_source == "table":
        return preset.prices.get(model)
    hostname = urlparse(base_url).hostname
    if hostname is not None and (hostname in {"localhost", "127.0.0.1", "::1"} or "." not in hostname):
        return Decimal(0), Decimal(0)
    with _PRICE_CACHES_LOCK:
        cache = _PRICE_CACHES.get(normalized_base_url(base_url))
        return cache.prices.get(model.removeprefix("models/")) if cache is not None else None


class ChatModel(Protocol):
    """The sole interface through which services invoke paid chat models."""

    def complete_json(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema: type[T],
        max_tokens: int,
        repair_of: str | None = None,
    ) -> tuple[T, Usage]: ...

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None: ...


class OpenAICompatibleChat:
    """Synchronous client for providers implementing the chat-completions API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        preset: Preset | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        attempts: int = _MAX_ATTEMPTS,
    ) -> None:
        self._base_url = normalized_base_url(base_url)
        self._sleep = sleep
        self._api_key = api_key
        self._preset = preset
        self._attempts = attempts
        self._client = client or httpx.Client(timeout=timeout)
        self._timeout = httpx.Timeout(timeout)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def estimate_micros(self, *, model: str, prompt_chars: int, max_tokens: int) -> int | None:
        """Estimate the maximum cost using a conservative characters-to-tokens ratio."""
        price = self._price_for(model)
        if price is None:
            return None
        prompt_price, completion_price = price
        prompt_tokens = math.ceil(prompt_chars / 4)
        return _micros(prompt_tokens * prompt_price + max_tokens * completion_price)

    @property
    def base_url(self) -> str:
        """The credential-free endpoint address, safe to show in a connection-test log."""
        return self._base_url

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
        """Make exactly one paid request and validate its JSON response."""
        messages: list[dict[str, str]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if repair_of is not None:
            messages.append({"role": "user", "content": f"{_REPAIR_INSTRUCTION}\n\nInvalid reply:\n{repair_of}"})
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if urlparse(self._base_url).hostname == "openrouter.ai":
            payload["usage"] = {"include": True}
            # Reasoning tokens count against ``max_tokens``; without this a reasoning model can return no content.
            payload["reasoning"] = {"effort": "none"}
            try:
                response = self._request("POST", "/chat/completions", json=payload)
            except ProviderUnavailable as error:
                if error.status_code != 400 or isinstance(error, LimitReached):
                    raise
                # Some models cannot disable reasoning and reject the field: send the request once without it.
                del payload["reasoning"]
                response = self._request("POST", "/chat/completions", json=payload)
        elif urlparse(self._base_url).hostname == "generativelanguage.googleapis.com":
            # Gemini 2.5 thinking tokens count against ``max_tokens`` and cut a long answer short.
            payload["reasoning_effort"] = "none"
            try:
                response = self._request("POST", "/chat/completions", json=payload)
            except ProviderUnavailable as error:
                if error.status_code != 400 or isinstance(error, LimitReached):
                    raise
                # Models that cannot switch thinking off reject the field: send the request once without it.
                del payload["reasoning_effort"]
                response = self._request("POST", "/chat/completions", json=payload)
        else:
            response = self._request("POST", "/chat/completions", json=payload)
        # The reply arrived, so the provider may have billed it: nothing below may claim ``never_billed``.
        try:
            body = response.json()
            choice = body["choices"][0]
            raw_reply = choice["message"]["content"]
            truncated = choice.get("finish_reason") == "length"
            usage = self._usage(body.get("usage", {}), model)
        except Exception as error:
            raise ProviderUnavailable("Provider returned an unusable chat response.") from error
        # A reasoning model can spend the whole token budget thinking and answer 200 with no content.
        if raw_reply is None:
            raw_reply = ""
        if not isinstance(raw_reply, str):
            raise ProviderUnavailable("Provider returned an unusable chat response.")
        return parse_reply(schema, raw_reply, usage, truncated=truncated), usage

    def _usage(self, response_usage: object, model: str) -> Usage:
        if not isinstance(response_usage, dict):
            response_usage = {}
        prompt_tokens = _integer(response_usage.get("prompt_tokens"))
        completion_tokens = _integer(response_usage.get("completion_tokens"))
        explicit_cost = _decimal(response_usage.get("cost"))
        if explicit_cost is not None:
            cost_micros: int | None = _micros(explicit_cost)
        else:
            price = self._price_for(model)
            cost_micros = None if price is None else _micros(prompt_tokens * price[0] + completion_tokens * price[1])
        return Usage(prompt_tokens, completion_tokens, cost_micros)

    def list_models(self) -> list[str]:
        """Return the model identifiers the provider offers, without a ``models/`` prefix."""
        response = self._request("GET", "/models")
        try:
            models = response.json()["data"]
        except (KeyError, TypeError, ValueError) as error:
            raise ProviderUnavailable("Provider returned an unusable model list.") from error
        if not isinstance(models, list):
            raise ProviderUnavailable("Provider returned an unusable model list.")
        ids = [model["id"] for model in models if isinstance(model, dict) and isinstance(model.get("id"), str)]
        return [model_id.removeprefix("models/") for model_id in ids]

    def price_per_token(self, model: str) -> tuple[Decimal, Decimal] | None:
        """Return the (prompt, completion) price per token, or ``None`` when no price is known."""
        return self._price_for(model)

    def _price_for(self, model: str) -> tuple[Decimal, Decimal] | None:
        if self._preset is not None and self._preset.price_source == "table":
            return self._preset.prices.get(model)
        if self._is_local():
            return Decimal(0), Decimal(0)
        with _PRICE_CACHES_LOCK:
            cache = _PRICE_CACHES.setdefault(self._base_url, _PriceCache())
            if not cache.fresh():
                cache.prices = self._load_prices()
                cache.loaded_at = time.monotonic()
                if _PRICE_WRITER is not None:
                    try:
                        _PRICE_WRITER(self._base_url, cache.prices)
                    except Exception:
                        # The price cache is an estimate aid; persistence must not fail a model call or leak details.
                        logging.getLogger(__name__).warning("provider price list persistence failed")
            return cache.prices.get(model.removeprefix("models/"))

    def _load_prices(self) -> dict[str, tuple[Decimal, Decimal]]:
        response = self._request("GET", "/models")
        try:
            models = response.json().get("data", [])
        except (AttributeError, ValueError) as error:
            raise ProviderUnavailable("Provider returned an unusable model list.") from error
        prices: dict[str, tuple[Decimal, Decimal]] = {}
        if isinstance(models, list):
            for model in models:
                if not isinstance(model, dict) or not isinstance(model.get("id"), str):
                    continue
                pricing = model.get("pricing")
                if not isinstance(pricing, dict):
                    continue
                prompt = _decimal(pricing.get("prompt"))
                completion = _decimal(pricing.get("completion"))
                if prompt is not None and completion is not None:
                    prices[model["id"].removeprefix("models/")] = (prompt, completion)
        return prices

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {**self._headers, **kwargs.pop("headers", {})}
        response: httpx.Response | None = None
        for attempt in range(self._attempts):
            try:
                response = self._client.request(
                    method, f"{self._base_url}{path}", headers=headers, timeout=self._timeout, **kwargs
                )
            except httpx.RequestError as error:
                raise ProviderUnavailable(
                    "Provider request failed.", never_billed=isinstance(error, _NEVER_SENT_ERRORS)
                ) from error
            if (
                response.status_code not in _RETRYABLE_STATUSES
                or attempt == self._attempts - 1
                or _limit_reason(response) is not None
            ):
                break
            self._sleep(_retry_delay(response, attempt))
        if response is None:
            raise ProviderUnavailable("Provider request failed.")
        if response.is_error:
            reason = _limit_reason(response)
            if reason is not None:
                raise LimitReached(reason, status_code=response.status_code)
            raise ProviderUnavailable(
                f"Provider responded with status {response.status_code}.",
                never_billed=True,
                status_code=response.status_code,
                reason=_safe_error_reason(response),
            )
        return response

    def _is_local(self) -> bool:
        """Treat localhost and single-label hosts (such as a compose service name) as free local servers."""
        hostname = urlparse(self._base_url).hostname
        return hostname is not None and (hostname in {"localhost", "127.0.0.1", "::1"} or "." not in hostname)


def _safe_error_reason(response: httpx.Response) -> str | None:
    """Return one allow-listed machine reason from an error body, never provider prose."""
    try:
        payload = response.json()
    except (ValueError, TypeError):
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None
    candidates = [error.get("status"), error.get("code")]
    details = error.get("details")
    if isinstance(details, list):
        candidates.extend(detail.get("reason") for detail in details if isinstance(detail, dict))
    for candidate in candidates:
        if isinstance(candidate, str) and _SAFE_ERROR_REASON.fullmatch(candidate):
            return candidate
    return None


def _limit_reason(response: httpx.Response) -> str | None:
    """Classify a permanent quota or payment refusal; the body is read, never kept.

    Gemini uses ``RESOURCE_EXHAUSTED`` for both short per-minute throttles and daily allowance exhaustion.
    Only the latter pauses a digest until its next scheduled run; the former remains retryable.
    """
    status = response.status_code
    if status == 402:
        return "credit"
    if status not in {400, 403, 429}:
        return None
    text = response.text
    if _CREDIT_WORDING.search(text):
        return "credit"
    if status == 429 and _DAILY_QUOTA_WORDING.search(text):
        return "quota"
    if status == 429 and _QUOTA_WORDING.search(text) and _retry_hint(response) is None:
        return "quota"
    return None


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    """Honour Gemini's retry delay, cap HTTP hints at 30 s, else back off."""
    gemini_delay = _gemini_retry_delay(response)
    if gemini_delay is not None and math.isfinite(gemini_delay) and gemini_delay >= 0:
        return gemini_delay
    requested = _http_retry_after(response)
    if requested is None:
        return float(2**attempt)
    if not math.isfinite(requested) or requested < 0:
        return float(2**attempt)
    return min(requested, _MAX_RETRY_AFTER_SECONDS)


def _retry_hint(response: httpx.Response) -> float | None:
    """Return a valid HTTP or Gemini retry delay without retaining provider text."""
    http_delay = _http_retry_after(response)
    return http_delay if http_delay is not None else _gemini_retry_delay(response)


def _http_retry_after(response: httpx.Response) -> float | None:
    """Return a numeric HTTP Retry-After header, if provided."""
    try:
        return float(response.headers["Retry-After"])
    except (KeyError, ValueError):
        return None


def _gemini_retry_delay(response: httpx.Response) -> float | None:
    """Read Gemini's structured ``RetryInfo`` duration without retaining provider text."""
    try:
        payload = response.json()
        error = payload.get("error") if isinstance(payload, dict) else None
        details = error.get("details") if isinstance(error, dict) else None
    except (ValueError, TypeError):
        return None
    if not isinstance(details, list):
        return None
    for detail in details:
        if not isinstance(detail, dict) or not str(detail.get("@type", "")).endswith("google.rpc.RetryInfo"):
            continue
        retry_delay = detail.get("retryDelay")
        if isinstance(retry_delay, str):
            match = _RETRY_DELAY.fullmatch(retry_delay)
            if match is not None:
                return float(match["seconds"])
    return None


def _decimal(value: object) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _integer(value: object) -> int:
    return value if isinstance(value, int) and value >= 0 else 0


def _micros(amount: Decimal) -> int:
    """Round up fractional micros so estimates never under-reserve."""
    return int((amount * Decimal(1_000_000)).to_integral_value(rounding="ROUND_CEILING"))
