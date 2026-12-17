"""The single reservation path for paid model calls."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.client import (
    ChatModel,
    LimitReached,
    ModelOutputInvalid,
    PriceUnknown,
    ProviderUnavailable,
    SignInExpired,
)
from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import AIConnection, CallPaper, Job, Review, Setting, SpendEntry
from arxiv_scrubber.domain.composition import Composition, serialize_composition
from arxiv_scrubber.services.actions import current_action

_REPAIR_INSTRUCTION_CHARS = len("Return only JSON matching the schema.\n\nInvalid reply:\n")


@dataclass(frozen=True)
class BudgetReached:
    """Returned when a paid request does not fit: which cap refused it, what is spent against it, and its size."""

    which: Literal["budget", "question_limit"]
    spent: int
    limit: int


def committed_micros(session: Session, day: str, *, review_id: int | None = None, stage: str | None = None) -> int:
    """Return settled costs plus active reservations in a day or review scope, optionally for one stage."""
    committed = case(
        (SpendEntry.status == "settled", SpendEntry.actual_micros),
        (SpendEntry.status == "reserved", SpendEntry.reserved_micros),
        else_=0,
    )
    statement = select(func.coalesce(func.sum(committed), 0)).where(SpendEntry.cost_class == "priced")
    if review_id is None:
        statement = statement.where(SpendEntry.day == day, SpendEntry.review_id.is_(None))
    else:
        statement = statement.where(SpendEntry.review_id == review_id)
    if stage is not None:
        statement = statement.where(SpendEntry.stage == stage)
    return int(session.scalar(statement) or 0)


def free_call_count(session: Session, day: str, *, connection_id: int | None = None) -> int:
    """Return recorded free model calls for a day, optionally for one connection."""
    statement = (
        select(func.count()).select_from(SpendEntry).where(SpendEntry.day == day, SpendEntry.cost_class == "free")
    )
    if connection_id is not None:
        statement = statement.where(SpendEntry.connection_id == connection_id)
    return int(session.scalar(statement) or 0)


def _begin_write(session: Session) -> None:
    """Take SQLite's write lock up front unless the session already holds it."""
    connection = session.connection()
    driver_connection = connection.connection.driver_connection
    if driver_connection is None or not driver_connection.in_transaction:
        connection.exec_driver_sql("BEGIN IMMEDIATE")


def reserve(
    session: Session,
    *,
    day: str,
    stage: str,
    model: str,
    estimate_micros: int,
    job_id: int | None,
    connection_id: int | None = None,
    cost_class: str = "priced",
    budget_micros: int | None = None,
    review_id: int | None = None,
    stage_cap_micros: int | None = None,
    action_id: int | None = None,
    attempt_kind: str | None = None,
    provider_url: str | None = None,
    connection_label: str | None = None,
    composition: str | None = None,
    paper_versions: list[int] | None = None,
) -> SpendEntry | BudgetReached:
    """Atomically reserve a call cost, or return ``BudgetReached`` naming the cap that refused it.

    The budget is checked first, then ``stage_cap_micros`` against what this stage has committed in the same
    scope. Only priced calls reserve money, so free and subscription calls are never refused.
    """
    if estimate_micros < 0:
        raise ValueError("estimate_micros must not be negative")
    if cost_class not in {"priced", "free", "subscription"}:
        raise ValueError("cost_class must be priced, free, or subscription")
    _begin_write(session)
    if review_id is None:
        settings = session.get(Setting, 1)
        if settings is None:
            raise RuntimeError("Settings have not been created.")
        budget = settings.daily_budget_micros if budget_micros is None else budget_micros
    else:
        review = session.get(Review, review_id)
        if review is None:
            raise RuntimeError("Review does not exist.")
        if review.limit_micros is None:
            raise RuntimeError("Review limit has not been set.")
        budget = review.limit_micros
    reserved_micros = estimate_micros if cost_class == "priced" else 0
    committed = committed_micros(session, day, review_id=review_id)
    if committed + reserved_micros > budget:
        return BudgetReached("budget", committed, budget)
    if stage_cap_micros is not None:
        stage_committed = committed_micros(session, day, review_id=review_id, stage=stage)
        if stage_committed + reserved_micros > stage_cap_micros:
            return BudgetReached("question_limit", stage_committed, stage_cap_micros)
    entry = SpendEntry(
        day=day,
        stage=stage,
        job_id=job_id,
        review_id=review_id,
        connection_id=connection_id,
        action_id=action_id,
        attempt_kind=attempt_kind,
        provider_url=provider_url,
        connection_label=connection_label,
        duration_ms=None,
        outcome=None,
        provider_status=None,
        composition=composition,
        model=model,
        cost_class=cost_class,
        reserved_micros=reserved_micros,
        actual_micros=None,
        input_tokens=None,
        output_tokens=None,
        status="reserved",
        created_at=utcnow_iso(),
        settled_at=None,
    )
    session.add(entry)
    session.flush()
    for paper_version_id in sorted(set(paper_versions or [])):
        session.add(CallPaper(spend_entry_id=entry.id, paper_version_id=paper_version_id))
    session.flush()
    return entry


def settle(
    session: Session,
    entry: SpendEntry,
    actual_micros: int,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    duration_ms: int | None = None,
    outcome: str | None = None,
    provider_status: int | None = None,
    cost_source: Literal["reported", "estimate"] | None = None,
) -> bool:
    """Record what the provider charged for a reserved request."""
    if actual_micros < 0:
        raise ValueError("actual_micros must not be negative")
    _begin_write(session)
    reclassified = entry.cost_class == "free" and actual_micros > 0
    if reclassified:
        entry.cost_class = "priced"
    entry.actual_micros = actual_micros if entry.cost_class == "priced" else 0
    entry.input_tokens = input_tokens
    entry.output_tokens = output_tokens
    entry.duration_ms = duration_ms
    entry.outcome = outcome
    entry.provider_status = provider_status
    entry.cost_source = cost_source
    entry.status = "settled"
    entry.settled_at = utcnow_iso()
    session.add(entry)
    session.flush()
    return reclassified


def release(
    session: Session,
    entry: SpendEntry,
    *,
    duration_ms: int | None = None,
    outcome: str | None = None,
    provider_status: int | None = None,
) -> None:
    """Release a reservation whose request provably never reached the provider."""
    _begin_write(session)
    entry.status = "released"
    entry.duration_ms = duration_ms
    entry.outcome = outcome
    entry.provider_status = provider_status
    entry.settled_at = utcnow_iso()
    session.add(entry)
    session.flush()


def paid_call[T: BaseModel](
    session: Session,
    llm: ChatModel,
    *,
    stage: str,
    model: str,
    job_id: int | None,
    system: str,
    user: str,
    schema: type[T],
    max_tokens: int,
    day: str | None = None,
    budget_micros: int | None = None,
    review_id: int | None = None,
    stage_cap_micros: int | None = None,
    connection_id: int | None = None,
    cost_class: str = "priced",
    draft_id: int | None = None,
    switch_on_refusal: bool = True,
    ledger_entries: list[SpendEntry] | None = None,
    composition: Composition | None = None,
    paper_versions: list[int] | None = None,
) -> T | BudgetReached | ModelOutputInvalid:
    """Reserve, execute, and settle up to one original request and one repair.

    Returns the parsed ``schema`` value, ``BudgetReached`` when a request does not fit today's budget or
    ``stage_cap_micros``, or ``ModelOutputInvalid`` when the reply (and its repair, if one fit) did not match
    the schema; it never raises ``ModelOutputInvalid``. A repair that does not fit returns the invalid reply,
    except when ``stage_cap_micros`` is set, where it returns ``BudgetReached`` like the first request.
    A provider failure raises ``ProviderUnavailable``.

    This function owns its ledger transactions: each reservation is committed before the model is called,
    and each settlement or release is committed at once, so no write transaction stays open across an HTTP
    call. The session's current transaction is therefore committed too; callers must not hold uncommitted
    work they rely on across this call.

    A reservation is released only when the request provably never reached the provider (a connect error)
    or the provider answered with a 4xx or 5xx status. Any other failure after the request was sent is
    settled at the reserved amount, as is a reply whose ``Usage.cost_micros`` is ``None`` (unknown cost).
    """
    current_llm, current_model = llm, model
    current_connection_id, current_cost_class = connection_id, cost_class
    attempt_kind: Literal["first", "retry", "switch"] = _attempt_kind(session, job_id)
    if current_connection_id is not None:
        connection = session.get(AIConnection, current_connection_id)
        if (
            connection is not None
            and switch_on_refusal
            and connection.unavailable_until is not None
            and connection.unavailable_until > utcnow_iso()
        ):
            # A prior call may already have switched this job's role. Re-select before issuing another refusal.
            from arxiv_scrubber.adapters.llm.factory import ModelRoleUnavailable, model_for

            try:
                reselected = model_for(session, stage, draft_id=draft_id)
            except ModelRoleUnavailable:
                pass
            else:
                current_llm, current_model = reselected.llm, reselected.model
                current_connection_id = reselected.connection.id
                current_cost_class = reselected.connection.cost_class or "priced"
    while True:
        refusal: LimitReached | SignInExpired
        try:
            return _paid_call_once(
                session,
                current_llm,
                stage=stage,
                model=current_model,
                job_id=job_id,
                system=system,
                user=user,
                schema=schema,
                max_tokens=max_tokens,
                day=day,
                budget_micros=budget_micros,
                review_id=review_id,
                stage_cap_micros=stage_cap_micros,
                connection_id=current_connection_id,
                cost_class=current_cost_class,
                ledger_entries=ledger_entries,
                composition=composition,
                paper_versions=paper_versions,
                attempt_kind=attempt_kind,
            )
        except LimitReached as error:
            if not switch_on_refusal or current_connection_id is None or error.reason not in {"quota", "credit"}:
                raise
            reason = error.reason
            refusal = error
        except SignInExpired as error:
            if not switch_on_refusal or current_connection_id is None:
                raise
            reason = "signed_out"
            refusal = error
        # Local import avoids the llm factory -> budget import cycle.
        from arxiv_scrubber.adapters.llm.factory import switch_after_refusal

        selected = switch_after_refusal(session, stage, current_connection_id, reason, draft_id=draft_id)
        if selected is None:
            raise refusal
        current_llm, current_model = selected.llm, selected.model
        current_connection_id, current_cost_class = selected.connection.id, selected.connection.cost_class or "priced"
        attempt_kind = "switch"


def _paid_call_once[T: BaseModel](
    session: Session,
    llm: ChatModel,
    *,
    stage: str,
    model: str,
    job_id: int | None,
    system: str,
    user: str,
    schema: type[T],
    max_tokens: int,
    day: str | None = None,
    budget_micros: int | None = None,
    review_id: int | None = None,
    stage_cap_micros: int | None = None,
    connection_id: int | None = None,
    cost_class: str = "priced",
    ledger_entries: list[SpendEntry] | None = None,
    composition: Composition | None = None,
    paper_versions: list[int] | None = None,
    attempt_kind: str = "first",
) -> T | BudgetReached | ModelOutputInvalid:
    """Perform one ledgered call; the public wrapper chooses a backup after durable refusals."""
    ledger_day = day or datetime.now(UTC).date().isoformat()
    first = _reserve_for_call(
        session,
        llm,
        day=ledger_day,
        stage=stage,
        model=model,
        job_id=job_id,
        prompt_chars=len(system) + len(user),
        max_tokens=max_tokens,
        budget_micros=budget_micros,
        review_id=review_id,
        stage_cap_micros=stage_cap_micros,
        connection_id=connection_id,
        cost_class=cost_class,
        composition=composition,
        paper_versions=paper_versions,
        attempt_kind=attempt_kind,
    )
    if isinstance(first, BudgetReached):
        session.commit()
        return first
    session.commit()
    try:
        try:
            return _complete_and_settle(
                session,
                llm,
                first,
                model=model,
                system=system,
                user=user,
                schema=schema,
                max_tokens=max_tokens,
                repair_of=None,
            )
        finally:
            if ledger_entries is not None:
                ledger_entries.append(first)
    except ModelOutputInvalid as invalid:
        repair = _reserve_for_call(
            session,
            llm,
            day=ledger_day,
            stage=stage,
            model=model,
            job_id=job_id,
            prompt_chars=len(system) + len(user) + len(invalid.raw_reply) + _REPAIR_INSTRUCTION_CHARS,
            max_tokens=max_tokens,
            budget_micros=budget_micros,
            review_id=review_id,
            stage_cap_micros=stage_cap_micros,
            connection_id=connection_id,
            cost_class=cost_class,
            composition=composition,
            paper_versions=paper_versions,
            attempt_kind="repair",
        )
        if isinstance(repair, BudgetReached):
            session.commit()
            return repair
        session.commit()
        try:
            return _complete_and_settle(
                session,
                llm,
                repair,
                model=model,
                system=system,
                user=user,
                schema=schema,
                max_tokens=max_tokens,
                repair_of=invalid.raw_reply,
            )
        finally:
            if ledger_entries is not None:
                ledger_entries.append(repair)


def _reserve_for_call(
    session: Session,
    llm: ChatModel,
    *,
    day: str,
    stage: str,
    model: str,
    job_id: int | None,
    prompt_chars: int,
    max_tokens: int,
    budget_micros: int | None,
    review_id: int | None,
    stage_cap_micros: int | None,
    connection_id: int | None,
    cost_class: str,
    composition: Composition | None,
    paper_versions: list[int] | None,
    attempt_kind: str,
) -> SpendEntry | BudgetReached:
    estimate = llm.estimate_micros(model=model, prompt_chars=prompt_chars, max_tokens=max_tokens)
    if estimate is None:
        raise PriceUnknown(model)
    return reserve(
        session,
        day=day,
        stage=stage,
        model=model,
        estimate_micros=estimate,
        job_id=job_id,
        connection_id=connection_id,
        cost_class=cost_class,
        budget_micros=budget_micros,
        review_id=review_id,
        stage_cap_micros=stage_cap_micros,
        action_id=current_action.get(),
        attempt_kind=attempt_kind,
        provider_url=_provider_url(llm),
        connection_label=_connection_label(session, connection_id),
        composition=serialize_composition(composition),
        paper_versions=paper_versions,
    )


def _complete_and_settle[T: BaseModel](
    session: Session,
    llm: ChatModel,
    entry: SpendEntry,
    *,
    model: str,
    system: str,
    user: str,
    schema: type[T],
    max_tokens: int,
    repair_of: str | None,
) -> T:
    started_at = perf_counter()
    try:
        result, usage = llm.complete_json(
            model=model,
            system=system,
            user=user,
            schema=schema,
            max_tokens=max_tokens,
            repair_of=repair_of,
        )
    except ModelOutputInvalid as error:
        _settle_and_commit(
            session,
            entry,
            error.usage.cost_micros,
            error.usage.prompt_tokens,
            error.usage.completion_tokens,
            duration_ms=_duration_ms(started_at),
            outcome="invalid_reply",
        )
        raise
    except ProviderUnavailable as error:
        outcome = "refused" if isinstance(error, (LimitReached, SignInExpired)) else "provider_error"
        if error.never_billed:
            release(
                session,
                entry,
                duration_ms=_duration_ms(started_at),
                outcome=outcome,
                provider_status=error.status_code,
            )
            session.commit()
        else:
            _settle_and_commit(
                session,
                entry,
                None,
                duration_ms=_duration_ms(started_at),
                outcome=outcome,
                provider_status=error.status_code,
            )
        raise
    except BaseException:
        _settle_and_commit(session, entry, None, duration_ms=_duration_ms(started_at), outcome="provider_error")
        raise
    _settle_and_commit(
        session,
        entry,
        usage.cost_micros,
        usage.prompt_tokens,
        usage.completion_tokens,
        duration_ms=_duration_ms(started_at),
        outcome="ok",
    )
    return result


def _settle_and_commit(
    session: Session,
    entry: SpendEntry,
    cost_micros: int | None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    duration_ms: int | None = None,
    outcome: str | None = None,
    provider_status: int | None = None,
) -> None:
    """Settle at the reported cost, or at the reserved amount when the cost is unknown."""
    settle(
        session,
        entry,
        entry.reserved_micros if cost_micros is None else cost_micros,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        duration_ms=duration_ms,
        outcome=outcome,
        provider_status=provider_status,
        cost_source="estimate" if cost_micros is None else "reported",
    )
    session.commit()


def _attempt_kind(session: Session, job_id: int | None) -> Literal["first", "retry"]:
    job = session.get(Job, job_id) if job_id is not None else None
    return "retry" if job is not None and job.attempts > 1 else "first"


def _connection_label(session: Session, connection_id: int | None) -> str | None:
    connection = session.get(AIConnection, connection_id) if connection_id is not None else None
    return connection.label if connection is not None else None


def _provider_url(llm: ChatModel) -> str | None:
    base_url = getattr(llm, "base_url", None)
    if not isinstance(base_url, str):
        return None
    parsed = urlsplit(base_url)
    if not parsed.scheme or parsed.hostname is None:
        return None
    host = parsed.hostname
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None:
        host = f"{host}:{port}"
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def _duration_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))
