"""The single-turn paper-question page."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Form, Request, Response
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.embed import Embedder, LazyEmbedder
from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, model_for
from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.services import ask as ask_service
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.status import safe_job_error
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])
_answer_lock = Lock()


@dataclass(frozen=True)
class AskPageState:
    kind: str
    provider: str | None = None


def _page_state(session: Session) -> AskPageState:
    if not ask_service.has_corpus(session):
        return AskPageState("empty")
    try:
        selection = model_for(session, "answer")
    except ModelRoleUnavailable:
        return AskPageState("model")
    return AskPageState("ready", selection.connection.label)


def _render_page(
    request: Request,
    session: Session,
    question: str = "",
    result: object | None = None,
    *,
    status_code: int = 200,
) -> Response:
    return render(
        request,
        "ask.html",
        status_code=status_code,
        show_nav=True,
        question=question,
        page_state=_page_state(session),
        result=result,
        result_kind=_result_kind(result),
        failure=failure_text(request, result.cause) if isinstance(result, ask_service.Failed) else None,
    )


def _render_result(request: Request, result: object, question: str) -> Response:
    return render(
        request,
        "ask_result.html",
        result=result,
        question=question,
        result_kind=_result_kind(result),
        failure=failure_text(request, result.cause) if isinstance(result, ask_service.Failed) else None,
    )


def _result_kind(result: object | None) -> str | None:
    if result is None:
        return None
    if result == "busy":
        return "busy"
    return type(result).__name__


@router.get("/ask")
def ask_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show a fresh paper-question form; answers are intentionally not retained."""
    return _render_page(request, session)


@router.post("/ask")
def answer_question(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    question: Annotated[str, Form()] = "",
) -> Response:
    """Answer a question synchronously, returning just the result area to HTMX."""
    if not _answer_lock.acquire(blocking=False):
        result: object = "busy"
    else:
        try:
            settings = session.get(Setting, 1)
            embedder: LazyEmbedder = request.app.state.ask_embedder
            embedder.use_model(settings.embedding_model if settings is not None else None)
            result = ask_service.ask(session, cast(Embedder, embedder), question, getattr(request.state, "lang", "en"))
        finally:
            _answer_lock.release()
    if request.headers.get("HX-Request") == "true":
        return _render_result(request, result, question)
    status_code = 422 if isinstance(result, ask_service.InvalidQuestion) else 200
    return _render_page(request, session, question, result, status_code=status_code)


def failure_text(request: Request, cause: str) -> str:
    """Use the same fixed failure labels as the status page."""
    return safe_job_error(cause, translator(request))
