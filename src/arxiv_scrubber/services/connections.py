"""AI connections: create, test and delete, with cost-class detection (ADR-0017, ADR-0019)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from time import monotonic
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from pydantic import BaseModel
from sqlalchemy import delete as sql_delete
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.catalog import valid_model_id
from arxiv_scrubber.adapters.llm.cli import CliChat, CliModelUnavailable
from arxiv_scrubber.adapters.llm.client import (
    LimitReached,
    ModelOutputInvalid,
    OpenAICompatibleChat,
    PriceUnknown,
    ProviderUnavailable,
    SignInExpired,
)
from arxiv_scrubber.adapters.llm.presets import PRESETS, offered_presets
from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Job,
    RoleBackup,
    RoleBinding,
    RoleSwitch,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.cli_runner.client import CliRunnerClient
from arxiv_scrubber.domain.composition import CompositionKind
from arxiv_scrubber.domain.errors import ConnectionInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.services.budget import BudgetReached, paid_call

TEST_TIMEOUT_SECONDS = 15.0
_LABEL_MAX = 80
_TEST_MAX_TOKENS = 64

# Fixed plain-language message keys stored in ``last_error``; the page translates them. Provider text never
# reaches them.
BAD_KEY = "connection.error.bad_key"
NO_CREDIT = "connection.error.no_credit"
FREE_LIMIT_USED = "connection.error.free_limit_used"
MODEL_UNAVAILABLE = "connection.error.model_unavailable"
NO_ANSWER = "connection.error.no_answer"
RATE_LIMITED = "connection.error.rate_limited"
PROVIDER_UNAVAILABLE = "connection.error.provider_unavailable"
BAD_REPLY = "connection.error.bad_reply"
NO_KNOWN_PRICE = "connection.error.no_known_price"
BUDGET_REACHED = "connection.error.budget_reached"
CLI_NOT_RUNNING = "connection.error.cli_not_running"
SIGN_IN_EXPIRED = "connection.error.sign_in_expired"
GEMINI_API_DISABLED = "connection.error.gemini_api_disabled"


class _Ping(BaseModel):
    ok: bool


@dataclass(frozen=True)
class ProbeResult:
    ok: bool
    # The message key of the failure; ``None`` on success.
    error: str | None = None
    model: str | None = None
    # The usable model chosen for each primary role, including a table-preset fallback.
    role_models: dict[str, str] = field(default_factory=dict)
    cost_class: str | None = None
    # The default model and provider status for a 404, enough for a translated user-facing explanation.
    error_model: str | None = None
    error_status: int | None = None
    # A bounded, redacted CLI message used only for an unavailable subscription model.
    detail: str | None = None
    # A previously working connection remains usable after a transient probe failure.
    kept_working: bool = False
    steps: tuple[ProbeStep, ...] = ()
    elapsed_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_micros: int | None = None
    checked_at: datetime | None = None


@dataclass(frozen=True)
class ProbeStep:
    """A redacted, display-safe record of one connection-test request."""

    method: str
    url: str
    latency_ms: int
    status_code: int | None
    detail: str | None = None


class _Failed(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def create(session: Session, *, preset: str, label: str, api_key: str, base_url: str | None = None) -> AIConnection:
    """Save an untested API connection; ``test`` decides whether it works and what it costs."""
    chosen = offered_presets().get(preset)
    if chosen is None or preset == "codex_chatgpt":
        raise ConnectionInvalid(Message("connection.preset_required"))
    label = label.strip()
    if not 1 <= len(label) <= _LABEL_MAX:
        raise ConnectionInvalid(Message("connection.label_length", {"max": _LABEL_MAX}))
    api_key = api_key.strip()
    if not api_key:
        raise ConnectionInvalid(Message("connection.key_required"))
    if chosen.base_url is None:
        base_url = (base_url or "").strip()
        if urlparse(base_url).scheme not in {"http", "https"} or not urlparse(base_url).hostname:
            raise ConnectionInvalid(Message("connection.address_invalid"))
    else:
        base_url = None
    connection = AIConnection(
        kind="api",
        preset=preset,
        label=label,
        base_url=base_url,
        api_key=api_key,
        status="untested",
        created_at=utcnow_iso(),
    )
    session.add(connection)
    session.commit()
    return connection


def create_cli(session: Session, *, label: str = "ChatGPT subscription") -> AIConnection:
    """Return the subscription connection without ever accepting a password or API key."""
    label = label.strip()
    if not 1 <= len(label) <= _LABEL_MAX:
        raise ConnectionInvalid(Message("connection.label_length", {"max": _LABEL_MAX}))
    existing = session.scalar(
        select(AIConnection)
        .join(RoleBinding, RoleBinding.connection_id == AIConnection.id)
        .where(AIConnection.kind == "cli", AIConnection.preset == "codex_chatgpt")
        .order_by(AIConnection.id)
        .limit(1)
    )
    if existing is None:
        existing = session.scalar(
            select(AIConnection)
            .where(AIConnection.kind == "cli", AIConnection.preset == "codex_chatgpt")
            .order_by(AIConnection.id)
            .limit(1)
        )
    if existing is not None:
        return existing
    connection = AIConnection(
        kind="cli",
        preset="codex_chatgpt",
        label=label,
        base_url=None,
        api_key=None,
        status="untested",
        created_at=utcnow_iso(),
    )
    session.add(connection)
    session.commit()
    return connection


def test(
    session: Session, connection_id: int, *, client: httpx.Client | None = None, model: str | None = None
) -> ProbeResult:
    """Check that a connection works and decide whether its calls cost money.

    ``model`` is the researcher's own choice: it is the only model tried, for both roles, with no fallback.

    The connection is listed, its price established (a known price, or a provider-reported zero), and one tiny
    schema-checked call is made through the spend ledger. The outcome is stored on this connection only: a
    failing test never touches another connection or any role binding, so a working connection stays in use.
    """
    connection = session.get(AIConnection, connection_id)
    if connection is None or connection.kind != "api":
        raise ConnectionInvalid(Message("connection.missing"))
    preset = PRESETS[connection.preset]
    llm = OpenAICompatibleChat(
        preset.base_url or connection.base_url or "",
        connection.api_key or "",
        client=client,
        preset=preset,
        timeout=TEST_TIMEOUT_SECONDS,
        attempts=1,
    )
    chosen = model.strip() if model else None
    started = monotonic()
    steps: list[ProbeStep] = []
    ledger: list[SpendEntry] = []
    tested_model: str | None = None
    reported_model: str | None = None
    role_models: dict[str, str] = {}
    error_model: str | None = None
    error_status: int | None = None
    transient = False
    try:
        listed_at = monotonic()
        try:
            models = llm.list_models()
        except ProviderUnavailable as unavailable:
            steps.append(_step(llm, "GET", "/models", listed_at, unavailable.status_code))
            raise
        steps.append(_step(llm, "GET", "/models", listed_at, 200, str(len(models))))
        probes: dict[str, tuple[str, str] | None] = {}
        for role in ROLES:
            default = preset.reading_model if role == "reading" else preset.judging_model
            candidates = preset.reading_candidates if role == "reading" else preset.judging_candidates
            models_to_try = (chosen,) if chosen else candidates or (default or (models[0] if models else None),)
            for candidate in models_to_try:
                if candidate is None or candidate not in models:
                    continue
                tested_model = candidate
                probe = probes.get(candidate)
                if probe is None and candidate not in probes:
                    try:
                        probe = _probe(session, connection, llm, models, candidate, steps, ledger)
                    except ProviderUnavailable as unavailable:
                        if unavailable.status_code not in {404, 422}:
                            raise
                        probes[candidate] = None
                        error_model, error_status = candidate, unavailable.status_code
                        continue
                    probes[candidate] = probe
                if probe is not None:
                    model, cost_class = probe
                    role_models[role] = model
                    reported_model = reported_model or model
                    break
            else:
                raise _Failed(MODEL_UNAVAILABLE)
    except _Failed as failure:
        error = failure.key
    except LimitReached as limit:
        error = NO_CREDIT if limit.reason == "credit" else FREE_LIMIT_USED
        error_status = limit.status_code
        # A spent allowance comes back by itself; an empty balance does not.
        transient = limit.reason != "credit"
    except ProviderUnavailable as unavailable:
        error = _classify(unavailable)
        error_model = tested_model if unavailable.status_code == 404 else None
        error_status = unavailable.status_code
        transient = _is_transient(unavailable.status_code)
    except PriceUnknown:
        error = NO_KNOWN_PRICE
    except ModelOutputInvalid:
        # ``paid_call`` raises it when the repair attempt also fails.
        error = BAD_REPLY
    else:
        connection.cost_class = cost_class
        connection.test_model = chosen or reported_model
        connection.status = "working"
        connection.last_error = None
        connection.unavailable_until = None
        connection.tested_at = utcnow_iso()
        _resume_paused_jobs(session, connection.id)
        session.commit()
        return ProbeResult(
            ok=True,
            model=reported_model,
            role_models=role_models,
            cost_class=cost_class,
            steps=tuple(steps),
            elapsed_ms=_elapsed_ms(started),
            input_tokens=sum(entry.input_tokens or 0 for entry in ledger),
            output_tokens=sum(entry.output_tokens or 0 for entry in ledger),
            cost_micros=sum(entry.actual_micros or 0 for entry in ledger),
            checked_at=datetime.now(UTC),
        )
    kept_working = connection.status == "working" and transient
    if not kept_working:
        connection.status = "failing"
    connection.last_error = error
    if chosen is not None:
        connection.test_model = chosen
    connection.tested_at = utcnow_iso()
    session.commit()
    return ProbeResult(
        ok=False,
        error=error,
        model=tested_model,
        error_model=error_model,
        error_status=error_status,
        kept_working=kept_working,
        steps=tuple(steps),
        elapsed_ms=_elapsed_ms(started),
        checked_at=datetime.now(UTC),
    )


def test_cli(session: Session, connection_id: int, *, runner: CliRunnerClient) -> ProbeResult:
    """Run the one short subscription probe through the bound Codex judging model."""
    connection = session.get(AIConnection, connection_id)
    if connection is None or connection.kind != "cli":
        raise ConnectionInvalid(Message("connection.missing"))
    model = PRESETS[connection.preset].judging_model
    if model is None:
        raise ConnectionInvalid(Message("connection.judging_model_missing"))
    detail: str | None = None
    try:
        result = paid_call(
            session,
            CliChat(runner),
            stage="connection_test",
            model=model,
            job_id=None,
            system='Reply with the JSON object {"ok": true}.',
            user="ping",
            schema=_Ping,
            max_tokens=_TEST_MAX_TOKENS,
            connection_id=connection.id,
            cost_class="subscription",
            switch_on_refusal=False,
            composition=[(CompositionKind.PROBE, 1, 4)],
        )
        if isinstance(result, (BudgetReached, ModelOutputInvalid)):
            raise _Failed(BAD_REPLY)
    except LimitReached:
        error = FREE_LIMIT_USED
    except SignInExpired:
        error = SIGN_IN_EXPIRED
    except CliModelUnavailable as unavailable:
        error, detail = MODEL_UNAVAILABLE, str(unavailable)
    except ProviderUnavailable as unavailable:
        error = CLI_NOT_RUNNING if unavailable.never_billed else NO_ANSWER
    except _Failed as failure:
        error = failure.key
    else:
        connection.cost_class = "subscription"
        connection.status = "working"
        connection.last_error = None
        connection.unavailable_until = None
        connection.tested_at = utcnow_iso()
        _resume_paused_jobs(session, connection.id)
        session.commit()
        return ProbeResult(ok=True, model=model, cost_class="subscription")
    connection.status = "failing"
    connection.last_error = error
    connection.tested_at = utcnow_iso()
    session.commit()
    return ProbeResult(ok=False, error=error, detail=detail)


def _resume_paused_jobs(session: Session, connection_id: int) -> None:
    """Run now the paused digest work whose current role is served by this working connection.

    A job is not tied to the connection that paused it, so one paused for another connection runs and pauses again
    at once; limit errors are never billed, so that costs nothing.
    """
    roles = set(session.scalars(select(RoleBinding.role).where(RoleBinding.connection_id == connection_id)))
    roles.update(session.scalars(select(RoleBackup.role).where(RoleBackup.connection_id == connection_id)))
    types: set[str] = set()
    if "judging" in roles:
        types.add("screen")
    if roles & {"reading", "judging", "judging_analysis"}:
        types.add("analyse_paper")
    if not types:
        return
    now = utcnow_iso()
    for job in session.scalars(
        select(Job).where(Job.type.in_(types), Job.status == "queued", Job.paused_reason.is_not(None))
    ):
        job.next_run_at, job.paused_reason = now, None


ROLES = ("reading", "judging")
ANALYSIS_ROLE = "judging_analysis"
ANSWERING_ROLE = "answering"
# Every role whose binding and backups the Researcher can edit; ``ROLES`` alone are bound when a connection is added.
EDITABLE_ROLES = (*ROLES, ANALYSIS_ROLE, ANSWERING_ROLE)
_MODEL_MAX = 200


def default_model(preset_key: str, role: str) -> tuple[str, bool] | None:
    """Return the preset's recommended model for a role and whether the offline evaluation covered it."""
    preset = PRESETS[preset_key]
    if role in {"reading", ANSWERING_ROLE}:
        model, evaluated = preset.reading_model, preset.reading_evaluated
    else:
        model, evaluated = preset.judging_model, preset.judging_evaluated
    return None if model is None else (model, evaluated)


def bind_defaults(
    session: Session,
    connection: AIConnection,
    tested_model: str | None = None,
    *,
    role_models: dict[str, str] | None = None,
) -> None:
    """Bind the connection's recommended models to every role that has no binding yet (ADR-0020).

    A preset with no recommendation (the compatible endpoint) falls back to the model its test used, which the
    offline evaluation does not cover.
    """
    for role in ROLES:
        chosen = default_model(connection.preset, role)
        found = (role_models or {}).get(role)
        if found is not None and len(found) <= _MODEL_MAX:
            chosen = (found, bool(chosen is not None and chosen[0] == found and chosen[1]))
        if chosen is None and tested_model is not None and len(tested_model) <= _MODEL_MAX:
            chosen = (tested_model, False)
        if chosen is None or session.get(RoleBinding, role) is not None:
            continue
        session.add(RoleBinding(role=role, connection_id=connection.id, model=chosen[0], evaluated=int(chosen[1])))
    session.flush()
    _resume_paused_jobs(session, connection.id)
    session.commit()


def bind_role(session: Session, role: str, connection_id: int, model: str, *, commit: bool = True) -> None:
    """Bind a role to a working API connection and a model name; only the preset's default counts as evaluated.

    Digest work paused for want of the role resumes at once.

    With ``commit=False`` the caller commits, so several roles can be saved all together or not at all.
    """
    if role not in EDITABLE_ROLES:
        raise ConnectionInvalid(Message("connection.role_invalid"))
    connection = session.get(AIConnection, connection_id)
    if connection is None or connection.kind not in {"api", "cli"} or connection.status != "working":
        raise ConnectionInvalid(Message("connection.working_required"))
    model = model.strip()
    if not 1 <= len(model) <= _MODEL_MAX or not valid_model_id(model):
        raise ConnectionInvalid(Message("connection.model_required"))
    chosen = default_model(connection.preset, role)
    evaluated = int(chosen is not None and chosen[0] == model and chosen[1])
    binding = session.get(RoleBinding, role)
    if binding is None:
        session.add(RoleBinding(role=role, connection_id=connection_id, model=model, evaluated=evaluated))
    else:
        binding.connection_id, binding.model, binding.evaluated = connection_id, model, evaluated
    session.flush()
    _resume_paused_jobs(session, connection_id)  # the connection is working: resume digest work paused for the role
    if commit:
        session.commit()


def use_recommended_roles(session: Session, connection_id: int) -> bool:
    """Make a safe connection primary for both roles, returning whether anything changed."""
    connection = _safe_suggested_connection(session, connection_id)
    changed = False
    for role in ROLES:
        chosen = default_model(connection.preset, role)
        if chosen is None:
            continue
        binding = session.get(RoleBinding, role)
        if binding is not None and (binding.connection_id, binding.model) == (connection.id, chosen[0]):
            continue
        bind_role(session, role, connection.id, chosen[0], commit=False)
        changed = True
    if changed:
        session.commit()
    return changed


def add_recommended_backups(session: Session, connection_id: int, roles: tuple[str, ...] = ROLES) -> bool:
    """Append a safe connection once per requested role using its recommended model."""
    connection = _safe_suggested_connection(session, connection_id)
    changed = False
    for role in roles:
        chosen = default_model(connection.preset, role)
        if (
            chosen is None
            or session.scalar(
                select(RoleBackup.position)
                .where(RoleBackup.role == role, RoleBackup.connection_id == connection.id)
                .limit(1)
            )
            is not None
        ):
            continue
        position = (
            int(
                session.scalar(select(func.coalesce(func.max(RoleBackup.position), 0)).where(RoleBackup.role == role))
                or 0
            )
            + 1
        )
        session.add(
            RoleBackup(role=role, position=position, connection_id=connection.id, model=chosen[0], allow_paid=0)
        )
        changed = True
    if changed:
        session.flush()
        _resume_paused_jobs(session, connection.id)
        session.commit()
    return changed


def suggested_backup(session: Session, role: str) -> AIConnection | None:
    """Return the first safe working connection that is absent from this role's chain."""
    if role not in EDITABLE_ROLES:
        return None
    used = {connection.id for connection, _, _, _ in role_chain(session, role)}
    rows = session.scalars(select(AIConnection).where(AIConnection.status == "working").order_by(AIConnection.id))
    for connection in rows:
        if (
            connection.id not in used
            and connection.cost_class in {"free", "subscription"}
            and default_model(connection.preset, role) is not None
        ):
            return connection
    return None


@dataclass(frozen=True)
class LimitPause:
    """A role that cannot run because its working connections are all refusing until a known time."""

    role: str
    label: str
    # The researcher-local time the primary connection is usable again; ``None`` when it needs a new sign-in.
    resumes_at: datetime | None
    suggestion_id: int | None
    suggestion_label: str | None
    # A working connection outside the role's chain that is not safe to add in one click.
    idle_label: str | None = None


def limit_pauses(session: Session) -> list[LimitPause]:
    """Return each primary role whose every working connection is refusing, with a safe spare to add."""
    settings = session.get(Setting, 1)
    try:
        zone = ZoneInfo(settings.time_zone if settings is not None else "UTC")
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo("UTC")
    now = utcnow_iso()
    result: list[LimitPause] = []
    for role in ROLES:
        working = [connection for connection, _, _, _ in role_chain(session, role) if connection.status == "working"]
        refusing = [c for c in working if c.unavailable_until is not None and c.unavailable_until > now]
        if not refusing or len(refusing) < len(working):
            continue
        until = refusing[0].unavailable_until or ""
        resumes_at = (
            None
            if until.startswith("9999-")
            else datetime.strptime(until, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).astimezone(zone)
        )
        spare = suggested_backup(session, role)
        used = {connection.id for connection, _, _, _ in role_chain(session, role)}
        idle = session.scalar(
            select(AIConnection)
            .where(AIConnection.status == "working", AIConnection.id.not_in(used))
            .order_by(AIConnection.id)
            .limit(1)
        )
        result.append(
            LimitPause(
                role,
                refusing[0].label,
                resumes_at,
                spare.id if spare else None,
                spare.label if spare else None,
                idle.label if idle is not None and spare is None else None,
            )
        )
    return result


def _safe_suggested_connection(session: Session, connection_id: int) -> AIConnection:
    """Validate the no-surprise-cost constraint for one-click role actions."""
    connection = session.get(AIConnection, connection_id)
    if connection is None or connection.status != "working" or connection.cost_class not in {"free", "subscription"}:
        raise ConnectionInvalid(Message("connection.working_required"))
    return connection


def drop_answering_binding(session: Session, *, commit: bool = True) -> None:
    """Remove the answering binding so paper questions use the reading role again (ADR-0035)."""
    binding = session.get(RoleBinding, ANSWERING_ROLE)
    if binding is not None:
        session.delete(binding)
        session.flush()
    if commit:
        session.commit()


def drop_analysis_override(session: Session) -> None:
    """Remove the migrated analysis binding so analysis uses the judging model (ADR-0020)."""
    binding = session.get(RoleBinding, ANALYSIS_ROLE)
    if binding is not None:
        session.delete(binding)
        session.commit()


def delete(session: Session, connection_id: int) -> None:
    """Delete a connection that no role uses."""
    connection = session.get(AIConnection, connection_id)
    if connection is None:
        raise ConnectionInvalid(Message("connection.missing"))
    bound = session.scalar(select(RoleBinding.role).where(RoleBinding.connection_id == connection_id).limit(1))
    bound = bound or session.scalar(select(RoleBackup.role).where(RoleBackup.connection_id == connection_id).limit(1))
    if bound is not None:
        raise ConnectionInvalid(Message("connection.in_use"))
    session.execute(
        sql_delete(RoleSwitch).where(
            (RoleSwitch.from_connection_id == connection_id) | (RoleSwitch.to_connection_id == connection_id)
        )
    )
    session.delete(connection)
    session.commit()


def role_chain(session: Session, role: str) -> list[tuple[AIConnection, str, bool, int | None]]:
    """Return the primary followed by the ordered backups for a known role."""
    if role not in EDITABLE_ROLES:
        raise ConnectionInvalid(Message("connection.role_invalid"))
    result: list[tuple[AIConnection, str, bool, int | None]] = []
    binding = session.get(RoleBinding, role)
    if binding is not None:
        connection = session.get(AIConnection, binding.connection_id)
        if connection is not None:
            result.append((connection, binding.model, True, None))
    for backup in session.scalars(select(RoleBackup).where(RoleBackup.role == role).order_by(RoleBackup.position)):
        connection = session.get(AIConnection, backup.connection_id)
        if connection is not None:
            result.append((connection, backup.model, bool(backup.allow_paid), backup.position))
    return result


def switches_today(session: Session, today: str) -> list[RoleSwitch]:
    """Return switch history for the supplied researcher's local date, newest first."""
    settings = session.get(Setting, 1)
    try:
        zone = ZoneInfo(settings.time_zone if settings is not None else "UTC")
    except (ZoneInfoNotFoundError, ValueError):
        zone = ZoneInfo("UTC")
    local_start = datetime.combine(date.fromisoformat(today), time.min, tzinfo=zone)
    start = local_start.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = (local_start + timedelta(days=1)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return list(
        session.scalars(
            select(RoleSwitch).where(RoleSwitch.at >= start, RoleSwitch.at < end).order_by(RoleSwitch.at.desc())
        )
    )


def add_backup(session: Session, role: str, connection_id: int, model: str, *, allow_paid: bool = False) -> RoleBackup:
    """Append a validated backup to a role chain."""
    if role not in EDITABLE_ROLES:
        raise ConnectionInvalid(Message("connection.role_invalid"))
    connection = session.get(AIConnection, connection_id)
    if connection is None:
        raise ConnectionInvalid(Message("connection.missing"))
    model = model.strip()
    if not 1 <= len(model) <= _MODEL_MAX:
        raise ConnectionInvalid(Message("connection.model_required"))
    position = (
        int(session.scalar(select(func.coalesce(func.max(RoleBackup.position), 0)).where(RoleBackup.role == role)) or 0)
        + 1
    )
    backup = RoleBackup(
        role=role, position=position, connection_id=connection_id, model=model, allow_paid=int(allow_paid)
    )
    session.add(backup)
    session.commit()
    return backup


def remove_backup(session: Session, role: str, position: int) -> None:
    backup = session.get(RoleBackup, (role, position))
    if backup is None:
        raise ConnectionInvalid(Message("connection.missing"))
    session.delete(backup)
    for later in session.scalars(select(RoleBackup).where(RoleBackup.role == role, RoleBackup.position > position)):
        later.position -= 1
    session.commit()


def move_backup(session: Session, role: str, position: int, direction: int) -> None:
    """Move a backup one place; invalid edges leave the chain unchanged."""
    target = position + direction
    backup, other = session.get(RoleBackup, (role, position)), session.get(RoleBackup, (role, target))
    if backup is None or other is None:
        return
    backup.position = 0
    session.flush()
    other.position = position
    session.flush()
    backup.position = target
    session.commit()


def _probe(
    session: Session,
    connection: AIConnection,
    llm: OpenAICompatibleChat,
    models: list[str],
    default_model: str | None,
    steps: list[ProbeStep],
    ledger: list[SpendEntry],
) -> tuple[str, str]:
    model = default_model or (models[0] if models else None)
    if model is None or model not in models:
        raise _Failed(MODEL_UNAVAILABLE)
    price = llm.price_per_token(model)
    if price is None:
        raise _Failed(NO_KNOWN_PRICE)
    cost_class = "free" if price == (Decimal(0), Decimal(0)) else "priced"
    probed_at = monotonic()
    try:
        result = paid_call(
            session,
            llm,
            stage="connection_test",
            model=model,
            job_id=None,
            system='Reply with the JSON object {"ok": true}.',
            user="ping",
            schema=_Ping,
            max_tokens=_TEST_MAX_TOKENS,
            connection_id=connection.id,
            cost_class=cost_class,
            switch_on_refusal=False,
            ledger_entries=ledger,
            composition=[(CompositionKind.PROBE, 1, 4)],
        )
    except ProviderUnavailable as unavailable:
        steps.append(_step(llm, "POST", "/chat/completions", probed_at, unavailable.status_code, model))
        raise
    steps.append(_step(llm, "POST", "/chat/completions", probed_at, 200, model))
    if isinstance(result, BudgetReached):
        raise _Failed(BUDGET_REACHED)
    if isinstance(result, ModelOutputInvalid):
        raise _Failed(BAD_REPLY)
    # A free connection whose call reports a price settles as priced, and is then a priced connection (ADR-0019).
    if not ledger:
        raise RuntimeError("Connection-test ledger entry is missing.")
    return model, ledger[-1].cost_class


def _step(
    llm: OpenAICompatibleChat,
    method: str,
    path: str,
    started: float,
    status_code: int | None,
    detail: str | None = None,
) -> ProbeStep:
    return ProbeStep(method, f"{llm.base_url.rstrip('/')}{path}", _elapsed_ms(started), status_code, detail)


def _elapsed_ms(started: float) -> int:
    return max(1, round((monotonic() - started) * 1000))


def _classify(error: ProviderUnavailable) -> str:
    if error.status_code == 400 and error.reason in {"API_KEY_INVALID", "INVALID_API_KEY", "UNAUTHENTICATED"}:
        return BAD_KEY
    if error.status_code == 403 and error.reason in {"PERMISSION_DENIED", "SERVICE_DISABLED"}:
        return GEMINI_API_DISABLED
    if error.status_code in {401, 403}:
        return BAD_KEY
    if error.status_code in {404, 422}:
        return MODEL_UNAVAILABLE
    if error.status_code == 429:
        return RATE_LIMITED
    if error.status_code is not None and 500 <= error.status_code < 600:
        return PROVIDER_UNAVAILABLE
    return NO_ANSWER


def _is_transient(status_code: int | None) -> bool:
    """A timeout or network failure (no status), a rate limit and a server error pass by themselves."""
    return status_code is None or status_code == 429 or 500 <= status_code < 600
