"""Answer one private question from the locally stored paper corpus."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace

from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.embed import Embedder
from arxiv_scrubber.adapters.llm.client import (
    ChatModel,
    LimitReached,
    ModelOutputInvalid,
    PriceUnknown,
    ProviderUnavailable,
)
from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, model_for
from arxiv_scrubber.adapters.store.models import Paper, Screening, Setting, SpendEntry
from arxiv_scrubber.adapters.store.vectors import nearest
from arxiv_scrubber.domain.composition import CompositionKind
from arxiv_scrubber.domain.quotes import quote_found
from arxiv_scrubber.services.budget import BudgetReached, paid_call
from arxiv_scrubber.services.prompts import (
    TRANSLATE_QUESTION_SYSTEM,
    answer_system,
    answer_user,
    translate_question_user,
)

_LOG = logging.getLogger("arxiv_scrubber")
_MAX_PAPERS = 30
_MAX_ANSWER_PAPERS = 5
_MAX_TOKENS = 1800
_TRANSLATION_MAX_TOKENS = 200
# A question text, the paper reference and the per-paper wrapper added around every title and abstract.
_QUESTION_CHARS = 500
_PAPER_WRAPPER_CHARS = 40


def estimate_question_micros(session: Session, llm: ChatModel, model: str, lang: str) -> int | None:
    """Estimate the cost of one question: the answer call over the most similar papers, plus a translation for ru/uk."""
    average = session.scalar(select(func.avg(func.length(Paper.title) + func.length(Paper.abstract)))) or 0
    papers_chars = _MAX_PAPERS * (int(average) + _PAPER_WRAPPER_CHARS)
    answer = llm.estimate_micros(
        model=model, prompt_chars=len(answer_system(lang)) + _QUESTION_CHARS + papers_chars, max_tokens=_MAX_TOKENS
    )
    if answer is None or lang not in {"ru", "uk"}:
        return answer
    translation = llm.estimate_micros(
        model=model,
        prompt_chars=len(TRANSLATE_QUESTION_SYSTEM) + _QUESTION_CHARS,
        max_tokens=_TRANSLATION_MAX_TOKENS,
    )
    return None if translation is None else answer + translation


class AnswerPaper(BaseModel):
    """One untrusted paper choice returned by the provider."""

    ref: str
    explanation: str = Field(max_length=400)
    quote: str = Field(max_length=600)


class AnswerReply(BaseModel):
    """The bounded structure accepted from the answering model."""

    papers: list[AnswerPaper]


class EnglishTranslation(BaseModel):
    """The bounded English retrieval query returned by the provider."""

    english: str = Field(min_length=1, max_length=500)


@dataclass(frozen=True)
class AnswerCard:
    paper_id: int
    arxiv_id: str
    title: str
    explanation: str
    quote: str
    score: int | None


@dataclass(frozen=True)
class Answer:
    cards: list[AnswerCard]
    considered: int
    retrieval_query: str = ""
    provenance: AnswerProvenance = field(default_factory=lambda: AnswerProvenance("", 0, 0, 0, 0, 0.0))


@dataclass(frozen=True)
class AnswerProvenance:
    model: str
    calls: int
    cost_micros: int
    input_tokens: int
    output_tokens: int
    duration_seconds: float


@dataclass(frozen=True)
class InvalidQuestion:
    pass


@dataclass(frozen=True)
class EmptyCorpus:
    pass


@dataclass(frozen=True)
class ModelUnavailable:
    pass


@dataclass(frozen=True)
class QuestionRefused:
    which: str
    spent: int
    limit: int


@dataclass(frozen=True)
class Failed:
    cause: str


AskResult = Answer | InvalidQuestion | EmptyCorpus | ModelUnavailable | QuestionRefused | Failed


def has_corpus(session: Session) -> bool:
    """Whether at least one stored paper can be searched without loading any paper text."""
    vector_ids = select(text("paper_id")).select_from(text("vec_papers"))
    return session.scalar(select(Paper.id).where(Paper.id.in_(vector_ids)).limit(1)) is not None


def ask(session: Session, embedder: Embedder, question: str, lang: str | None) -> AskResult:
    """Answer a valid question without retaining either its text or the model's reply."""
    started = time.monotonic()
    try:
        result = _ask(session, embedder, question, lang)
        if isinstance(result, Answer):
            return replace(result, provenance=replace(result.provenance, duration_seconds=time.monotonic() - started))
        return result
    finally:
        _LOG.info("paper question completed", extra={"duration_seconds": time.monotonic() - started})


def _ask(session: Session, embedder: Embedder, question: str, lang: str | None) -> AskResult:
    if not 3 <= len(question) <= 500:
        return InvalidQuestion()
    if not has_corpus(session):
        return EmptyCorpus()
    try:
        selection = model_for(session, "answer")
    except ModelRoleUnavailable:
        return ModelUnavailable()
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")

    retrieval_question = question
    ledger_entries: list[SpendEntry] = []
    if lang in {"ru", "uk"}:
        try:
            translation = paid_call(
                session,
                selection.llm,
                stage="answer",
                model=selection.model,
                job_id=None,
                system=TRANSLATE_QUESTION_SYSTEM,
                user=translate_question_user(question),
                schema=EnglishTranslation,
                max_tokens=_TRANSLATION_MAX_TOKENS,
                stage_cap_micros=settings.question_limit_micros,
                connection_id=selection.connection.id,
                cost_class=selection.connection.cost_class or "priced",
                ledger_entries=ledger_entries,
                composition=[(CompositionKind.QUESTION, 1, len(question))],
            )
        except (ProviderUnavailable, LimitReached, PriceUnknown) as error:
            _LOG.info("paper question translation failed", extra={"failure_class": type(error).__name__})
        else:
            if isinstance(translation, BudgetReached):
                return QuestionRefused(translation.which, translation.spent, translation.limit)
            if isinstance(translation, ModelOutputInvalid):
                _LOG.info("paper question translation failed", extra={"failure_class": type(translation).__name__})
            else:
                retrieval_question = translation.english

    paper_ids = [
        int(key) for key, _ in nearest(session, "vec_papers", embedder.embed([retrieval_question])[0], _MAX_PAPERS)
    ]
    papers = _papers_in_retrieval_order(session, paper_ids)
    refs = {f"P{index}": paper for index, paper in enumerate(papers, start=1)}
    try:
        outcome = paid_call(
            session,
            selection.llm,
            stage="answer",
            model=selection.model,
            job_id=None,
            system=answer_system(lang),
            user=answer_user(question, [(ref, paper.title, paper.abstract) for ref, paper in refs.items()]),
            schema=AnswerReply,
            max_tokens=_MAX_TOKENS,
            stage_cap_micros=settings.question_limit_micros,
            connection_id=selection.connection.id,
            cost_class=selection.connection.cost_class or "priced",
            ledger_entries=ledger_entries,
            composition=[
                (CompositionKind.QUESTION, 1, len(question)),
                (
                    CompositionKind.PAPER_CARD,
                    len(papers),
                    sum(len(paper.title) + len(paper.abstract) for paper in papers),
                ),
            ],
        )
    except (ProviderUnavailable, LimitReached, PriceUnknown) as error:
        return Failed(type(error).__name__)
    if isinstance(outcome, BudgetReached):
        return QuestionRefused(outcome.which, outcome.spent, outcome.limit)
    if isinstance(outcome, ModelOutputInvalid):
        return Failed(type(outcome).__name__)
    return Answer(
        _cards(session, outcome, refs),
        len(papers),
        retrieval_question,
        _provenance(ledger_entries),
    )


def _provenance(entries: list[SpendEntry]) -> AnswerProvenance:
    """Summarize exactly the ledger entries produced by this in-memory question."""
    models = " / ".join(dict.fromkeys(entry.model for entry in entries))
    return AnswerProvenance(
        models,
        len(entries),
        sum(entry.actual_micros or 0 for entry in entries),
        sum(entry.input_tokens or 0 for entry in entries),
        sum(entry.output_tokens or 0 for entry in entries),
        0.0,
    )


def _papers_in_retrieval_order(session: Session, paper_ids: list[int]) -> list[Paper]:
    papers = {paper.id: paper for paper in session.scalars(select(Paper).where(Paper.id.in_(paper_ids)))}
    return [papers[paper_id] for paper_id in paper_ids if paper_id in papers]


def _cards(session: Session, reply: AnswerReply, refs: dict[str, Paper]) -> list[AnswerCard]:
    cards: list[AnswerCard] = []
    used: set[str] = set()
    for item in reply.papers:
        if len(cards) == _MAX_ANSWER_PAPERS:
            break
        paper = refs.get(item.ref)
        if paper is None or item.ref in used:
            continue
        used.add(item.ref)
        if not quote_found(item.quote, paper.abstract):
            continue
        screening = session.scalar(
            select(Screening)
            .where(Screening.paper_id == paper.id, Screening.paper_version == paper.latest_version)
            .order_by(Screening.id.desc())
            .limit(1)
        )
        cards.append(
            AnswerCard(
                paper.id,
                paper.arxiv_id,
                paper.title,
                item.explanation,
                item.quote,
                screening.score if screening else None,
            )
        )
    return cards
