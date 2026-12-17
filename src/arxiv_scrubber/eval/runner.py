"""Run labelled samples through the production prompts and spend ledger."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.embed import Embedder
from arxiv_scrubber.adapters.llm.client import ChatModel, ModelOutputInvalid, PriceUnknown, ProviderUnavailable
from arxiv_scrubber.adapters.store.models import SpendEntry
from arxiv_scrubber.domain.composition import Composition, CompositionKind
from arxiv_scrubber.domain.relevance import Group, place
from arxiv_scrubber.domain.verdicts import enforce_evidence
from arxiv_scrubber.eval.sample import RelevanceLabel, Sample, VerdictLabel
from arxiv_scrubber.services.analyse import AnalysisReply, EvidenceReply, decision_request
from arxiv_scrubber.services.budget import BudgetReached, committed_micros, paid_call
from arxiv_scrubber.services.judge import (
    JUDGE_BASE_TOKENS,
    JUDGE_BATCH_SIZE,
    JUDGE_TOKENS_PER_PAPER,
    JudgedPaper,
    JudgeReply,
)
from arxiv_scrubber.services.prompts import (
    ANALYSE_SYSTEM,
    DECIDE_SYSTEM,
    EVIDENCE_SYSTEM,
    JUDGE_SYSTEM,
    SCREEN_SYSTEM,
    analyse_user,
    in_language,
    judge_user,
    truncate_analysis_text,
)
from arxiv_scrubber.services.ranking import rank_similarity
from arxiv_scrubber.services.screen import ScreenVerdict

Stage = Literal["screen", "analyse", "judge"]
SCREEN_MAX_TOKENS = 200
ANALYSE_MAX_TOKENS = 2000
EVIDENCE_MAX_TOKENS = 4000
SCREEN_FLOOR = 0.70
ANALYSE_FLOOR = 0.80


@dataclass(frozen=True)
class ModelResult:
    model: str
    calls: int
    cost_micros: int
    cost_per_item_micros: int | None
    top_ten_precision: float | None = None
    threshold_accuracy: float | None = None
    verdict_agreement: float | None = None
    group_precision: float | None = None
    relation_agreement: float | None = None
    partial: bool = False
    unavailable: bool = False
    budget_exhausted: bool = False


@dataclass(frozen=True)
class EvaluationReport:
    stage: Stage
    day: str
    budget_micros: int
    provisional: bool
    models: tuple[ModelResult, ...]
    cheapest_model: str | None
    partial: bool
    not_evaluated: str | None = None

    def as_dict(self) -> dict[str, object]:
        """Return only JSON-compatible report data."""
        return {
            "stage": self.stage,
            "ledger_day": self.day,
            "budget_micros": self.budget_micros,
            "provisional": self.provisional,
            "partial": self.partial,
            "not_evaluated": self.not_evaluated,
            "cheapest_model_meeting_floor": self.cheapest_model,
            "models": [
                {
                    "model": item.model,
                    "calls": item.calls,
                    "cost_micros": item.cost_micros,
                    "cost_per_item_micros": item.cost_per_item_micros,
                    "top_ten_precision": item.top_ten_precision,
                    "threshold_accuracy": item.threshold_accuracy,
                    "verdict_agreement": item.verdict_agreement,
                    "group_precision": item.group_precision,
                    "relation_agreement": item.relation_agreement,
                    "partial": item.partial,
                    "unavailable": item.unavailable,
                }
                for item in self.models
            ],
        }


def evaluate(
    session: Session,
    *,
    sample: Sample,
    models: list[str],
    stage: Stage,
    llm: ChatModel,
    embedder: Embedder | None,
    budget_micros: int,
    day: str,
    threshold: int,
    reader_model: str | None = None,
    language: str | None = None,
) -> EvaluationReport:
    """Evaluate every requested model until the dedicated budget is exhausted."""
    if not models:
        raise ValueError("at least one model is required")
    if budget_micros < 0:
        raise ValueError("budget_micros must not be negative")
    if stage == "screen" and embedder is None:
        raise ValueError("screen evaluation requires an embedder for score ties")
    if stage == "analyse" and not sample.verdicts:
        return EvaluationReport(
            stage=stage,
            day=day,
            budget_micros=budget_micros,
            provisional=sample.profile.provisional,
            models=(),
            cheapest_model=None,
            partial=False,
            not_evaluated="not evaluated — no labels",
        )

    start_id = int(session.scalar(select(func.coalesce(func.max(SpendEntry.id), 0))) or 0)
    run_budget_micros = committed_micros(session, day) + budget_micros
    results: list[ModelResult] = []
    partial = False
    for model in models:
        if stage == "judge":
            result = _evaluate_judge(session, sample, model, llm, run_budget_micros, day, start_id, language)
        elif stage == "screen":
            if embedder is None:
                raise RuntimeError("screen evaluation requires an embedder for score ties")
            result = _evaluate_screen(
                session, sample, model, llm, embedder, run_budget_micros, day, threshold, start_id
            )
        else:
            result = _evaluate_analysis(
                session, sample, model, llm, run_budget_micros, day, start_id, reader_model, language
            )
        results.append(result)
        partial = partial or result.partial
        if result.budget_exhausted:
            break
    return EvaluationReport(
        stage=stage,
        day=day,
        budget_micros=budget_micros,
        provisional=sample.profile.provisional,
        models=tuple(results),
        cheapest_model=_cheapest(stage, results),
        partial=partial,
    )


def _evaluate_screen(
    session: Session,
    sample: Sample,
    model: str,
    llm: ChatModel,
    embedder: Embedder,
    budget_micros: int,
    day: str,
    threshold: int,
    start_id: int,
) -> ModelResult:
    similarities = _similarities(sample, embedder)
    scores: list[tuple[RelevanceLabel, int, float, bool]] = []
    partial = False
    unavailable = False
    budget_exhausted = False
    for label, similarity in zip(sample.relevance, similarities, strict=True):
        try:
            result = paid_call(
                session,
                llm,
                stage="eval",
                model=model,
                job_id=None,
                system=SCREEN_SYSTEM,
                user=_screen_user(sample, label),
                schema=ScreenVerdict,
                max_tokens=SCREEN_MAX_TOKENS,
                day=day,
                budget_micros=budget_micros,
                composition=_profile_composition(sample, [label]),
            )
        except ModelOutputInvalid:
            scores.append((label, 0, similarity, False))
            continue
        except (PriceUnknown, ProviderUnavailable):
            partial = True
            unavailable = True
            break
        if isinstance(result, BudgetReached):
            partial = True
            budget_exhausted = True
            break
        if isinstance(result, ModelOutputInvalid):
            scores.append((label, 0, similarity, False))
        else:
            scores.append((label, result.score, similarity, True))
    ranked = sorted(scores, key=lambda item: (-item[3], -item[1], -item[2], item[0].arxiv_id))[:10]
    top_precision = _fraction(valid and label.label == "relevant" for label, _, _, valid in ranked)
    accuracy = _fraction((score >= threshold) == (label.label == "relevant") for label, score, _, _ in scores)
    calls, cost = _cost(session, start_id, day, model)
    return ModelResult(
        model=model,
        calls=calls,
        cost_micros=cost,
        cost_per_item_micros=cost // len(scores) if scores else None,
        top_ten_precision=top_precision,
        threshold_accuracy=accuracy,
        partial=partial,
        unavailable=unavailable,
        budget_exhausted=budget_exhausted,
    )


def _evaluate_analysis(
    session: Session,
    sample: Sample,
    model: str,
    llm: ChatModel,
    budget_micros: int,
    day: str,
    start_id: int,
    reader_model: str | None = None,
    language: str | None = None,
) -> ModelResult:
    """Evaluate ``model``; a different ``reader_model`` reads the paper first, as in production."""
    by_paper: dict[tuple[str, int], list[VerdictLabel]] = {}
    for label in sample.verdicts:
        by_paper.setdefault((label.arxiv_id, label.version), []).append(label)
    agreements: list[bool] = []
    evaluated_items = 0
    partial = False
    unavailable = False
    budget_exhausted = False
    claims = [(claim.id, claim.text) for claim in sample.profile.claims]
    for labels in by_paper.values():
        text = sample.text_for(labels[0])
        title, abstract = _title_and_abstract(sample, labels[0])
        system, user = (
            in_language(ANALYSE_SYSTEM, "explanation", language),
            analyse_user(claims, truncate_analysis_text(text)),
        )
        try:
            if reader_model and reader_model != model:
                evidence = paid_call(
                    session,
                    llm,
                    stage="eval",
                    model=reader_model,
                    job_id=None,
                    system=EVIDENCE_SYSTEM,
                    user=user,
                    schema=EvidenceReply,
                    max_tokens=EVIDENCE_MAX_TOKENS,
                    day=day,
                    budget_micros=budget_micros,
                    composition=_analysis_composition(claims, text),
                )
                if isinstance(evidence, BudgetReached):
                    partial = True
                    budget_exhausted = True
                    break
                if not isinstance(evidence, ModelOutputInvalid):
                    system, user = (
                        in_language(DECIDE_SYSTEM, "explanation", language),
                        decision_request(claims, title, abstract, evidence),
                    )
            result = paid_call(
                session,
                llm,
                stage="eval",
                model=model,
                job_id=None,
                system=system,
                user=user,
                schema=AnalysisReply,
                max_tokens=ANALYSE_MAX_TOKENS,
                day=day,
                budget_micros=budget_micros,
                composition=_analysis_composition(claims, text),
            )
        except ModelOutputInvalid:
            evaluated_items += 1
            agreements.extend(False for _ in labels)
            continue
        except (PriceUnknown, ProviderUnavailable):
            partial = True
            unavailable = True
            break
        if isinstance(result, BudgetReached):
            partial = True
            budget_exhausted = True
            break
        if isinstance(result, ModelOutputInvalid):
            evaluated_items += 1
            agreements.extend(False for _ in labels)
        else:
            evaluated_items += 1
            replies = {item.claim_id: item for item in result.verdicts}
            for label in labels:
                reply = replies.get(label.claim_id)
                actual = "unrelated"
                if reply is not None:
                    actual = enforce_evidence(reply.verdict, reply.quote, text, abstract)[0].value
                agreements.append(actual == label.expected)
    calls, cost = _cost(session, start_id, day, model)
    return ModelResult(
        model=model,
        calls=calls,
        cost_micros=cost,
        cost_per_item_micros=cost // evaluated_items if evaluated_items else None,
        verdict_agreement=_fraction(agreements),
        partial=partial,
        unavailable=unavailable,
        budget_exhausted=budget_exhausted,
    )


def _title_and_abstract(sample: Sample, label: VerdictLabel) -> tuple[str, str]:
    matching = next((item for item in sample.relevance if item.arxiv_id == label.arxiv_id), None)
    return ("", "") if matching is None else (matching.title, matching.abstract)


def _evaluate_judge(
    session: Session,
    sample: Sample,
    model: str,
    llm: ChatModel,
    budget_micros: int,
    day: str,
    start_id: int,
    language: str | None = None,
) -> ModelResult:
    # Labelled papers carry no full text, so the abstract judgement always stands in evaluation.
    placed: list[tuple[RelevanceLabel, Group]] = []
    relation_hits: list[bool] = []
    judged = 0
    partial = False
    unavailable = False
    budget_exhausted = False
    profile = sample.profile
    claims = [claim.text for claim in profile.claims]

    def ask(
        batch: Sequence[RelevanceLabel], numbered: list[tuple[int, str, str]]
    ) -> dict[int, JudgedPaper] | BudgetReached | None:
        try:
            result = paid_call(
                session,
                llm,
                stage="eval",
                model=model,
                job_id=None,
                system=in_language(JUDGE_SYSTEM, "reason", language),
                user=judge_user(list(profile.topics), [], list(profile.methods), claims, numbered),
                schema=JudgeReply,
                max_tokens=JUDGE_BASE_TOKENS + JUDGE_TOKENS_PER_PAPER * len(numbered),
                day=day,
                budget_micros=budget_micros,
                composition=_profile_composition(sample, batch),
            )
        except ModelOutputInvalid:
            return None
        if isinstance(result, BudgetReached):
            return result
        if not isinstance(result, JudgeReply):
            return None
        replies = {entry.id: entry for entry in result.papers}
        expected_ids = {number for number, _, _ in numbered}
        return replies if len(replies) == len(numbered) and set(replies) == expected_ids else None

    for start in range(0, len(sample.relevance), JUDGE_BATCH_SIZE):
        batch = sample.relevance[start : start + JUDGE_BATCH_SIZE]
        numbered = [(number, label.title, label.abstract) for number, label in enumerate(batch, start=1)]
        try:
            replies = ask(batch, numbered)
        except (PriceUnknown, ProviderUnavailable):
            partial = True
            unavailable = True
            break
        if isinstance(replies, BudgetReached):
            partial = True
            budget_exhausted = True
            break
        if replies is None:
            replies = {}
            for number, label in enumerate(batch, start=1):
                try:
                    retry = ask([label], [(number, label.title, label.abstract)])
                except (PriceUnknown, ProviderUnavailable):
                    partial = True
                    unavailable = True
                    break
                if isinstance(retry, BudgetReached):
                    partial = True
                    budget_exhausted = True
                    break
                if retry is not None:
                    replies[number] = retry[number]
            if partial:
                break
        judged += len(batch)
        for number, label in enumerate(batch, start=1):
            reply = replies.get(number)
            group = Group.NONE if reply is None else place(reply.relation, reply.topic, reply.method)
            placed.append((label, group))
            if label.relation is not None:
                relation_hits.append(reply is not None and reply.relation is label.relation)
    calls, cost = _cost(session, start_id, day, model)
    return ModelResult(
        model=model,
        calls=calls,
        cost_micros=cost,
        cost_per_item_micros=cost // judged if judged else None,
        group_precision=_fraction(_group_correct(label, group) for label, group in placed if group is not Group.NONE),
        relation_agreement=_fraction(relation_hits),
        partial=partial,
        unavailable=unavailable,
        budget_exhausted=budget_exhausted,
    )


def _group_correct(label: RelevanceLabel, group: Group) -> bool:
    """Whether a paper the model made visible is rightly visible, and in the labelled group when one is given."""
    return group is label.group if label.group is not None else label.label == "relevant"


def _similarities(sample: Sample, embedder: Embedder) -> list[float]:
    profile = [*sample.profile.topics, *(claim.text for claim in sample.profile.claims)]
    vectors = embedder.embed(profile + [f"{item.title}\n{item.abstract}" for item in sample.relevance])
    return [rank_similarity(vector, vectors[: len(profile)], [], []) for vector in vectors[len(profile) :]]


def _screen_user(sample: Sample, label: RelevanceLabel) -> str:
    lines = [
        "Research interests:",
        *(f"- {topic}" for topic in sample.profile.topics),
        "Research claims:",
        *(f"- {claim.text}" for claim in sample.profile.claims),
    ]
    return "\n".join(lines) + f"\n\nPaper title: {label.title}\nPaper abstract: {label.abstract}"


def _profile_composition(sample: Sample, labels: Sequence[RelevanceLabel]) -> Composition:
    """Kinds, counts and sizes of a screening or judgement request; labelled papers carry abstracts only."""
    profile = sample.profile
    return [
        (CompositionKind.TOPIC, len(profile.topics), sum(len(topic) for topic in profile.topics)),
        (CompositionKind.CLAIM, len(profile.claims), sum(len(claim.text) for claim in profile.claims)),
        (CompositionKind.TITLE, len(labels), sum(len(label.title) for label in labels)),
        (CompositionKind.ABSTRACT, len(labels), sum(len(label.abstract) for label in labels)),
    ]


def _analysis_composition(claims: list[tuple[int, str]], text: str) -> Composition:
    return [
        (CompositionKind.CLAIM, len(claims), sum(len(claim) for _, claim in claims)),
        (CompositionKind.FULL_TEXT, 1, len(text)),
    ]


def _cost(session: Session, start_id: int, day: str, model: str) -> tuple[int, int]:
    rows = session.execute(
        select(SpendEntry.actual_micros).where(
            SpendEntry.id > start_id,
            SpendEntry.day == day,
            SpendEntry.stage == "eval",
            SpendEntry.model == model,
            SpendEntry.status == "settled",
        )
    ).scalars()
    costs = [cost for cost in rows if cost is not None]
    return len(costs), sum(costs)


def _fraction(values: Iterable[bool]) -> float | None:
    entries = list(values)
    return sum(entries) / len(entries) if entries else None


def _cheapest(stage: Stage, results: list[ModelResult]) -> str | None:
    adequate: list[ModelResult] = []
    for result in results:
        if result.partial:
            continue
        if stage == "judge":
            continue  # no quality floor is accepted for the judge stage yet
        metric = result.top_ten_precision if stage == "screen" else result.verdict_agreement
        floor = SCREEN_FLOOR if stage == "screen" else ANALYSE_FLOOR
        if metric is not None and metric >= floor and result.cost_per_item_micros is not None:
            adequate.append(result)
    if not adequate:
        return None
    return min(adequate, key=lambda item: (item.cost_per_item_micros, item.model)).model
