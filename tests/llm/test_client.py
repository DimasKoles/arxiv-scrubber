"""Contract tests for the OpenAI-compatible chat adapter."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import BaseModel

from arxiv_scrubber.adapters.llm import client as client_module
from arxiv_scrubber.adapters.llm.client import (
    ModelOutputInvalid,
    OpenAICompatibleChat,
    ProviderUnavailable,
    set_price_writer,
)


class Reply(BaseModel):
    answer: str


def _client(handler: httpx.MockTransport, sleep: Callable[[float], None] = lambda _: None) -> OpenAICompatibleChat:
    return OpenAICompatibleChat(
        "https://provider.test/v1",
        "api-key-that-must-not-leak",
        client=httpx.Client(transport=handler),
        sleep=sleep,
    )


def test_complete_json_parses_response_and_uses_provider_cost() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer api-key-that-must-not-leak"
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer":"yes"}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "cost": 0.000012},
            },
        )

    answer, usage = _client(httpx.MockTransport(handler)).complete_json(
        model="model", system="system", user="user", schema=Reply, max_tokens=10
    )

    assert answer == Reply(answer="yes")
    assert usage.prompt_tokens == 3
    assert usage.completion_tokens == 4
    assert usage.cost_micros == 12


def test_complete_json_prices_usage_when_provider_omits_cost() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer":"yes"}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            },
        )

    client = _client(httpx.MockTransport(handler))
    answer, usage = client.complete_json(model="model", system="system", user="user", schema=Reply, max_tokens=10)

    assert answer == Reply(answer="yes")
    assert usage.cost_micros == 11
    assert client.estimate_micros(model="model", prompt_chars=16, max_tokens=10) == 24


def test_complete_json_retries_a_429_twice_at_most() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer":"yes"}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0},
            },
        )

    answer, _ = _client(httpx.MockTransport(handler)).complete_json(
        model="model", system="system", user="user", schema=Reply, max_tokens=10
    )

    assert answer.answer == "yes"
    assert attempts == 3


def test_invalid_output_keeps_raw_reply_out_of_exception_text() -> None:
    raw = "not-json secret-untrusted-model-output"

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": raw}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0},
            },
        )

    with pytest.raises(ModelOutputInvalid) as captured:
        _client(httpx.MockTransport(handler)).complete_json(
            model="model", system="system", user="user", schema=Reply, max_tokens=10
        )

    assert captured.value.raw_reply == raw
    assert raw not in str(captured.value)


def test_repair_request_includes_untrusted_reply_only_in_request_body() -> None:
    raw = "{broken"

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode()
        assert raw in body
        assert "Return only JSON matching the schema" in body
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer":"fixed"}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0},
            },
        )

    answer, _ = _client(httpx.MockTransport(handler)).complete_json(
        model="model", system="system", user="user", schema=Reply, max_tokens=10, repair_of=raw
    )

    assert answer.answer == "fixed"


def test_transport_error_does_not_leak_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("api-key-that-must-not-leak", request=request)

    with pytest.raises(ProviderUnavailable) as captured:
        _client(httpx.MockTransport(handler)).complete_json(
            model="model", system="system", user="user", schema=Reply, max_tokens=10
        )

    assert "api-key-that-must-not-leak" not in str(captured.value)


def _ok() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": '{"answer":"yes"}'}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0},
        },
    )


def _complete(client: OpenAICompatibleChat) -> object:
    return client.complete_json(model="model", system="system", user="user", schema=Reply, max_tokens=10)


def test_retry_backs_off_one_then_two_seconds_without_retry_after() -> None:
    responses = [httpx.Response(503), httpx.Response(429), _ok()]
    sleeps: list[float] = []

    _complete(_client(httpx.MockTransport(lambda _: responses.pop(0)), sleeps.append))

    assert sleeps == [1.0, 2.0]


def test_retry_honours_retry_after_capped_at_thirty_seconds() -> None:
    responses = [
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.Response(503, headers={"Retry-After": "600"}),
        _ok(),
    ]
    sleeps: list[float] = []

    _complete(_client(httpx.MockTransport(lambda _: responses.pop(0)), sleeps.append))

    assert sleeps == [7.0, 30.0]


def test_gemini_per_minute_quota_retries_after_its_recorded_hint() -> None:
    responses = [
        httpx.Response(
            429,
            json={
                "error": {
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.RetryInfo",
                            "retryDelay": "61s",
                        },
                        {
                            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                            "metadata": {"quota_limit": "GenerateRequestsPerMinutePerProject"},
                        },
                    ],
                }
            },
        ),
        _ok(),
    ]
    sleeps: list[float] = []

    _complete(_client(httpx.MockTransport(lambda _: responses.pop(0)), sleeps.append))

    assert responses == []
    assert sleeps == [61.0]


def test_retry_ignores_an_unusable_retry_after() -> None:
    responses = [httpx.Response(429, headers={"Retry-After": "soon"}), _ok()]
    sleeps: list[float] = []

    _complete(_client(httpx.MockTransport(lambda _: responses.pop(0)), sleeps.append))

    assert sleeps == [1.0]


def test_exhausted_retries_do_not_sleep_after_the_last_attempt() -> None:
    sleeps: list[float] = []

    with pytest.raises(ProviderUnavailable) as captured:
        _complete(_client(httpx.MockTransport(lambda _: httpx.Response(503)), sleeps.append))

    assert sleeps == [1.0, 2.0]
    assert captured.value.never_billed is True


def test_connect_error_is_never_billed_but_a_read_timeout_may_be() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def stall(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderUnavailable) as refused:
        _complete(_client(httpx.MockTransport(refuse)))
    with pytest.raises(ProviderUnavailable) as stalled:
        _complete(_client(httpx.MockTransport(stall)))

    assert refused.value.never_billed is True
    assert stalled.value.never_billed is False


def test_unusable_200_body_may_have_been_billed() -> None:
    with pytest.raises(ProviderUnavailable) as captured:
        _complete(_client(httpx.MockTransport(lambda _: httpx.Response(200, content=b"garbage"))))

    assert captured.value.never_billed is False


def test_price_list_is_shared_across_clients_for_24_hours() -> None:
    model_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal model_requests
        model_requests += 1
        return httpx.Response(
            200, json={"data": [{"id": "model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}
        )

    transport = httpx.MockTransport(handler)
    assert _client(transport).estimate_micros(model="model", prompt_chars=16, max_tokens=10) == 24
    assert _client(transport).estimate_micros(model="model", prompt_chars=16, max_tokens=10) == 24
    assert model_requests == 1
    assert all("api-key-that-must-not-leak" not in key for key in client_module._PRICE_CACHES)


def test_loading_a_price_list_calls_the_injected_persistence_callback() -> None:
    saved: list[tuple[str, dict[str, object]]] = []
    set_price_writer(lambda base_url, prices: saved.append((base_url, prices)))

    assert (
        _client(
            httpx.MockTransport(
                lambda _: httpx.Response(
                    200, json={"data": [{"id": "model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}
                )
            )
        ).estimate_micros(model="model", prompt_chars=4, max_tokens=1)
        == 3
    )

    assert saved == [
        ("https://provider.test/v1", {"model": (client_module.Decimal("0.000001"), client_module.Decimal("0.000002"))})
    ]


def test_price_list_is_reloaded_after_24_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    model_requests = 0
    now = 1000.0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal model_requests
        model_requests += 1
        return httpx.Response(200, json={"data": []})

    monkeypatch.setattr(client_module.time, "monotonic", lambda: now)
    client = _client(httpx.MockTransport(handler))
    client.estimate_micros(model="model", prompt_chars=1, max_tokens=1)
    now += 24 * 3600 - 1
    client.estimate_micros(model="model", prompt_chars=1, max_tokens=1)
    assert model_requests == 1
    now += 2
    client.estimate_micros(model="model", prompt_chars=1, max_tokens=1)
    assert model_requests == 2


def test_single_label_host_is_a_free_local_server() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("a local server needs no price list")

    local = OpenAICompatibleChat(
        "http://ollama:11434/v1", "key", client=httpx.Client(transport=httpx.MockTransport(handler))
    )

    assert local.estimate_micros(model="any", prompt_chars=1000, max_tokens=1000) == 0


def _openrouter(handler: Callable[[httpx.Request], httpx.Response]) -> OpenAICompatibleChat:
    return OpenAICompatibleChat(
        "https://openrouter.ai/api/v1",
        "api-key-that-must-not-leak",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _: None,
    )


@pytest.mark.parametrize("content", [None, ""])
def test_reply_without_content_is_invalid_output_not_an_outage(content: str | None) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": content, "reasoning_details": [{"text": "secret"}]},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 200, "cost": 0.0001},
            },
        )

    with pytest.raises(ModelOutputInvalid) as captured:
        _complete(_client(httpx.MockTransport(handler)))

    assert captured.value.raw_reply == ""
    assert captured.value.usage.completion_tokens == 200
    assert captured.value.usage.cost_micros == 100
    assert "secret" not in str(captured.value)


def test_openrouter_request_disables_reasoning() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _ok()

    _complete(_openrouter(handler))

    assert bodies[0]["reasoning"] == {"effort": "none"}


def test_non_openrouter_request_has_no_reasoning_field() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _ok()

    _complete(_client(httpx.MockTransport(handler)))

    assert "reasoning" not in bodies[0]


def test_openrouter_400_is_retried_once_without_the_reasoning_field() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "reasoning is mandatory"}}) if len(bodies) == 1 else _ok()

    _complete(_openrouter(handler))

    assert ["reasoning" in body for body in bodies] == [True, False]


def test_openrouter_repeated_400_is_not_retried_more_than_once() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "bad"}})

    with pytest.raises(ProviderUnavailable) as captured:
        _complete(_openrouter(handler))

    assert len(bodies) == 2
    assert captured.value.never_billed is True


def _reply(content: str | None, finish_reason: str = "stop") -> Callable[[httpx.Request], httpx.Response]:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0},
            },
        )

    return handler


@pytest.mark.parametrize("wrapper", ["```json\n{body}\n```", "```\n{body}\n```", "  ```JSON\n{body}```\n"])
def test_reply_wrapped_in_a_code_fence_is_accepted(wrapper: str) -> None:
    handler = _reply(wrapper.format(body='{"answer":"yes"}'))

    result, _ = _client(httpx.MockTransport(handler)).complete_json(  # type: ignore[misc]
        model="model", system="system", user="user", schema=Reply, max_tokens=10
    )

    assert result == Reply(answer="yes")


@pytest.mark.parametrize(
    ("content", "finish_reason", "reason"),
    [
        ("", "stop", "empty_reply"),
        (None, "length", "truncated"),
        ('{"answer": "cut off mid', "length", "truncated"),
        ("Sorry, I cannot do that.", "stop", "not_json"),
        ('{"other": 1}', "stop", "schema_mismatch"),
    ],
)
def test_rejected_reply_carries_a_reason_code(content: str | None, finish_reason: str, reason: str) -> None:
    with pytest.raises(ModelOutputInvalid) as captured:
        _complete(_client(httpx.MockTransport(_reply(content, finish_reason))))

    assert captured.value.reason == reason


def _gemini(handler: Callable[[httpx.Request], httpx.Response]) -> OpenAICompatibleChat:
    return OpenAICompatibleChat(
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "api-key-that-must-not-leak",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda _: None,
    )


def test_gemini_request_switches_thinking_off() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _ok()

    _complete(_gemini(handler))

    assert bodies[0]["reasoning_effort"] == "none"


def test_gemini_400_is_retried_once_without_reasoning_effort() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return (
            httpx.Response(400, json={"error": {"message": "cannot disable thinking"}}) if len(bodies) == 1 else _ok()
        )

    _complete(_gemini(handler))

    assert ["reasoning_effort" in body for body in bodies] == [True, False]
