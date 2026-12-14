"""Paper-question page states and its private synchronous action."""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable
from arxiv_scrubber.services.ask import Answer, AnswerCard, Failed, InvalidQuestion, QuestionRefused
from arxiv_scrubber.web import app as web_app
from arxiv_scrubber.web import ask as ask_web
from arxiv_scrubber.web.app import create_app

from .web_helpers import csrf_from


def _ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ask_web.ask_service, "has_corpus", lambda _: True)
    monkeypatch.setattr(
        ask_web,
        "model_for",
        lambda *_: SimpleNamespace(connection=SimpleNamespace(label="Example provider")),
    )


def _form(client: TestClient, question: str) -> dict[str, str]:
    return {"csrf_token": csrf_from(client, "/ask"), "question": question}


def test_ask_page_is_private(account: TestClient) -> None:
    assert account.get("/ask").status_code == 303


def test_warming_an_embedder_for_existing_papers_does_not_block_startup(
    config, sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Event()
    release = Event()

    class BlockingEmbedder:
        def __init__(self, *_: object) -> None:
            pass

        def use_model(self, _: str | None) -> None:
            pass

        @property
        def dim(self) -> int:
            started.set()
            assert release.wait(timeout=1)
            return 384

    monkeypatch.setattr(web_app, "LazyEmbedder", BlockingEmbedder)
    monkeypatch.setattr(web_app.ask_service, "has_corpus", lambda _: True)
    app = create_app(config, session_factory=sessions)

    assert not started.is_set()
    try:
        with TestClient(app):
            assert started.wait(timeout=1)
    finally:
        release.set()


def test_ask_page_has_a_menu_entry(signed_in: TestClient) -> None:
    response = signed_in.get("/ask")

    assert response.status_code == 200
    assert response.text.index('<a href="/search"') < response.text.index('<a href="/ask"')
    assert "Questions are answered from papers already collected." in response.text
    assert 'href="/review/start"' in response.text


def test_ready_page_discloses_provider_and_uses_htmx(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _ready(monkeypatch)

    response = signed_in.get("/ask")

    assert 'hx-post="/ask"' in response.text
    assert 'hx-disabled-elt="#ask-submit"' in response.text
    assert "Preparing the answer" in response.text
    assert "Example provider" in response.text


def test_answer_cards_and_reload_are_not_retained(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _ready(monkeypatch)
    result = Answer(
        [AnswerCard(7, "2601.00007", "A matching paper", "It measures the topic.", "The measured value is 7.", 88)],
        12,
    )
    monkeypatch.setattr(ask_web.ask_service, "ask", lambda *_: result)

    response = signed_in.post("/ask", data=_form(signed_in, "What measured the topic?"), headers={"HX-Request": "true"})

    assert response.status_code == 200
    assert "12 stored papers were considered." in response.text
    assert 'href="/papers/7"' in response.text
    assert "arXiv:2601.00007" in response.text
    assert "It measures the topic." in response.text
    assert "The measured value is 7." in response.text
    assert "88/100" in response.text
    assert "What measured the topic?" not in signed_in.get("/ask").text


def test_answer_card_marks_an_undelimited_tex_quote_as_code(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ready(monkeypatch)
    quote = r"The threshold is p_{\text{th}} = 0.962(3)%."
    monkeypatch.setattr(
        ask_web.ask_service,
        "ask",
        lambda *_: Answer([AnswerCard(7, "2601.00007", "A matching paper", "It measures the topic.", quote, 88)], 1),
    )

    response = signed_in.post("/ask", data=_form(signed_in, "What measured the topic?"))

    assert '<code class="tex-fragment">p_{\\text{th}} = 0.962(3)%</code>' in response.text


def test_answer_cards_use_the_singular_considered_papers_label(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ready(monkeypatch)
    result = Answer(
        [AnswerCard(7, "2601.00007", "A matching paper", "It measures the topic.", "The measured value is 7.", 88)], 1
    )
    monkeypatch.setattr(ask_web.ask_service, "ask", lambda *_: result)

    response = signed_in.post("/ask", data=_form(signed_in, "What measured the topic?"), headers={"HX-Request": "true"})

    assert "1 stored paper was considered." in response.text


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (InvalidQuestion(), "The question must be 3 to 500 characters long."),
        (QuestionRefused("question_limit", 10, 10), "Today's question limit has been reached."),
        (QuestionRefused("budget", 10, 10), "Today's spending budget has been reached."),
        (Failed("ProviderUnavailable"), "Provider unavailable"),
        (Answer([], 4), "No stored paper answers this question."),
    ],
)
def test_ask_result_states_keep_the_question_when_retrying(
    signed_in: TestClient, monkeypatch: pytest.MonkeyPatch, result: object, expected: str
) -> None:
    _ready(monkeypatch)
    monkeypatch.setattr(ask_web.ask_service, "ask", lambda *_: result)
    question = "A valid question"

    response = signed_in.post("/ask", data=_form(signed_in, question))

    assert response.status_code in {200, 422}
    assert expected in response.text
    assert f">{question}</textarea>" in response.text


def test_model_unavailable_blocks_the_form(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ask_web.ask_service, "has_corpus", lambda _: True)
    monkeypatch.setattr(ask_web, "model_for", lambda *_: (_ for _ in ()).throw(ModelRoleUnavailable("answer")))

    response = signed_in.get("/ask")

    assert "No model is set up to answer questions." in response.text
    assert 'href="/connections"' in response.text
    assert 'name="question"' not in response.text
