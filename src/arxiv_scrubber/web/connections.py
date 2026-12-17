"""AI connection wizard and model roles page (US-01..US-04; AC-01, AC-02, AC-04, AC-06, AC-08, AC-15)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated
from urllib.parse import urlparse

import httpx
from babel.support import Translations
from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.catalog import ModelChoice, choices_for_preset
from arxiv_scrubber.adapters.llm.client import OpenAICompatibleChat, ProviderUnavailable
from arxiv_scrubber.adapters.llm.presets import PRESETS, codex_subscription_enabled, offered_presets
from arxiv_scrubber.adapters.store.models import AIConnection, ProfileTopic, RoleBinding, SpendEntry
from arxiv_scrubber.cli_runner.client import CliRunnerClient, DeviceCode, RunnerError
from arxiv_scrubber.domain.errors import ConnectionInvalid
from arxiv_scrubber.services import connections as service
from arxiv_scrubber.services.actions import action_context, close_action, open_action
from arxiv_scrubber.services.connections import ANALYSIS_ROLE, ANSWERING_ROLE, EDITABLE_ROLES, ROLES, ProbeResult
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import render_message, role_title
from arxiv_scrubber.web.settings import mask_key
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

# The option cards in display order; the ChatGPT subscription card joins them with the Codex CLI runner.
CARD_ORDER = ("gemini", "openrouter", "openai", "anthropic", "openrouter_free")


def _titles(gettext: Callable[[str], str]) -> dict[str, str]:
    return {
        "gemini": gettext("Free Gemini key"),
        "openrouter": gettext("OpenRouter key"),
        "openai": gettext("OpenAI key"),
        "anthropic": gettext("Anthropic key"),
        "openrouter_free": gettext("Free models via OpenRouter"),
        "compatible": gettext("Other compatible endpoint"),
        "codex_chatgpt": gettext("ChatGPT subscription"),
    }


def _role_titles(translations: Translations) -> dict[str, str]:
    return {role: role_title(role, translations) for role in EDITABLE_ROLES}


# English titles: the default label stored for a new connection.
TITLES = _titles(str)


def provider_client() -> httpx.Client | None:
    """The HTTP client for connection tests; tests override it with a recorded provider."""
    return None


def cli_runner_client() -> CliRunnerClient:
    """The private runner used only by the subscription wizard and adapter."""
    return CliRunnerClient()


def _connection_lines(
    session: Session,
    titles: dict[str, str],
    *,
    current_test: ProbeResult | None = None,
    connection_id: int | None = None,
) -> list[dict[str, object]]:
    free_counts = dict(
        session.execute(
            select(SpendEntry.connection_id, func.count())
            .where(SpendEntry.cost_class == "free", SpendEntry.connection_id.is_not(None))
            .group_by(SpendEntry.connection_id)
        ).all()
    )
    return [
        {
            "id": row.id,
            "label": row.label,
            "title": titles[row.preset],
            "masked_key": mask_key(row.api_key),
            "status": row.status,
            "cost_class": row.cost_class,
            "preset": row.preset,
            "request_count": int(free_counts.get(row.id, 0)),
            "last_error": row.last_error,
            "tested_at": (
                datetime.strptime(row.tested_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC) if row.tested_at else None
            ),
            "test_model": row.test_model,
            "test_latency_ms": current_test.elapsed_ms if current_test and row.id == connection_id else None,
            "signed_out": row.status == "signed_out" or row.unavailable_until == "9999-12-31T00:00:00Z",
            "unavailable_at": (
                datetime.strptime(row.unavailable_until, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
                if row.unavailable_until
                else None
            ),
            "unavailable": bool(
                row.unavailable_until and row.unavailable_until > datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            ),
        }
        for row in session.scalars(select(AIConnection).order_by(AIConnection.id))
    ]


def _needs_profile(session: Session) -> bool:
    return session.scalar(select(ProfileTopic.id).limit(1)) is None


def _list_page(request: Request, session: Session, *, flash: list[tuple[str, str]] | None = None) -> Response:
    titles = _titles(translator(request).gettext)
    lines = _connection_lines(session, titles)
    return render(
        request,
        "connections.html",
        show_nav=True,
        flash=flash or [],
        card_order=CARD_ORDER,
        titles=titles,
        subscription_enabled=codex_subscription_enabled(),
        lines=lines,
        needs_connection=not lines,
        needs_profile=_needs_profile(session),
        result=None,
        result_connection_id=None,
    )


def _model_candidates(preset_key: str) -> list[dict[str, str]]:
    """The models a researcher may pick when connecting: the preset's candidates, with per-million prices."""
    preset = PRESETS[preset_key]
    candidates = dict.fromkeys(preset.reading_candidates + preset.judging_candidates)
    return [
        {
            "id": model,
            "input": _price_per_million(preset.prices[model][0]),
            "output": _price_per_million(preset.prices[model][1]),
        }
        for model in candidates
        if model in preset.prices
    ]


def _price_per_million(value: Decimal) -> str:
    return f"{value * 1_000_000:.2f}"


def _dialog(
    request: Request,
    preset_key: str,
    *,
    label: str = "",
    base_url: str = "",
    result: ProbeResult | None = None,
    connection_id: int | None = None,
    error: str | None = None,
    device_code: DeviceCode | None = None,
    needs_profile: bool = False,
    suggest_roles: bool = False,
    refresh_list: bool = False,
    status_code: int = 200,
    model: str = "",
    action_id: int | None = None,
) -> Response:
    """The pop-up (an HTMX fragment); without HTMX the same content is a full page."""
    preset = PRESETS[preset_key]
    htmx = request.headers.get("HX-Request") == "true"
    response = render(
        request,
        "connections/_dialog.html" if htmx else "connection_new.html",
        status_code=status_code,
        show_nav=not htmx,
        preset=preset,
        title=_titles(translator(request).gettext)[preset_key],
        label=label,
        base_url=base_url,
        result=result,
        connection_id=connection_id,
        error=error,
        device_code=device_code,
        needs_profile=needs_profile,
        suggest_roles=suggest_roles,
        model=model,
        model_choices=_model_candidates(preset_key),
        action_id=action_id,
    )
    if refresh_list and htmx:
        response.headers["HX-Trigger"] = "connections-changed"
    return response


@router.get("/connections")
def connections_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """List the option cards and the saved connections, whose keys are only ever shown masked."""
    return _list_page(request, session)


@router.get("/connections/list")
def connections_list(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Refresh only the saved-connection list after a successful wizard test."""
    lines = _connection_lines(session, _titles(translator(request).gettext))
    return render(request, "connections/_list.html", lines=lines, result=None, result_connection_id=None)


@router.get("/connections/new/{preset_key}")
def new_connection(request: Request, preset_key: str) -> Response:
    """Show the step-by-step instructions of one option with its key field and Test button."""
    if preset_key not in offered_presets():
        raise HTTPException(404)
    return _dialog(request, preset_key)


@router.post("/connections")
def add_connection(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    client: Annotated[httpx.Client | None, Depends(provider_client)],
    preset: Annotated[str, Form()] = "",
    label: Annotated[str, Form()] = "",
    api_key: Annotated[str, Form()] = "",
    base_url: Annotated[str, Form()] = "",
    model: Annotated[str, Form()] = "",
) -> Response:
    """Save an option's key and test it; a failing test leaves every working connection and role untouched.

    ``model`` is optional: empty tries the preset's candidates in order; one of the candidates is the only model tried.
    """
    if preset not in offered_presets():
        raise HTTPException(404)
    if model and model not in {choice["id"] for choice in _model_candidates(preset)}:
        raise HTTPException(422)
    label = label.strip() or TITLES[preset]
    try:
        connection = service.create(session, preset=preset, label=label, api_key=api_key, base_url=base_url)
        result = _test(session, connection, client, model)
    except ConnectionInvalid as invalid:
        return _dialog(
            request,
            preset,
            label=label,
            base_url=base_url,
            model=model,
            error=render_message(invalid.message, translator(request)),
            status_code=422,
        )
    except OperationalError as error:
        if "database is locked" not in str(error.orig).lower():
            raise
        session.rollback()
        return _dialog(
            request,
            preset,
            label=label,
            base_url=base_url,
            model=model,
            error=translator(request).gettext("The database is busy. Please try again."),
            status_code=503,
        )
    return _dialog(
        request,
        preset,
        label=label,
        base_url=base_url,
        model=model,
        result=result,
        connection_id=connection.id,
        needs_profile=_needs_profile(session),
        suggest_roles=result.ok and _can_suggest_roles(session, connection.id),
        refresh_list=result.ok,
    )


@router.post("/connections/codex/start")
def start_codex_sign_in(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    runner: Annotated[CliRunnerClient, Depends(cli_runner_client)],
) -> Response:
    """Start the provider-owned device flow; the app neither sees nor stores a password."""
    _require_codex_subscription()
    try:
        device_code = runner.start_sign_in()
    except RunnerError:
        return _dialog(
            request,
            "codex_chatgpt",
            error=translator(request).gettext("Start the subscription profile, then try again."),
        )
    connection = service.create_cli(session)
    return _dialog(request, "codex_chatgpt", connection_id=connection.id, device_code=device_code)


@router.get("/connections/{connection_id}/codex-status")
def codex_sign_in_status(
    request: Request,
    connection_id: int,
    session: Annotated[Session, Depends(get_session)],
    runner: Annotated[CliRunnerClient, Depends(cli_runner_client)],
    device_url: str = "",
    device_code: str = "",
) -> Response:
    _require_codex_subscription()
    connection = session.get(AIConnection, connection_id)
    if connection is None or connection.kind != "cli":
        raise HTTPException(404)
    device = _device_code(device_url, device_code)
    try:
        signed_in = runner.signed_in()
        expired = not signed_in and bool(getattr(runner, "device_code_expired", lambda: False)())
    except RunnerError:
        return _dialog(
            request,
            connection.preset,
            connection_id=connection_id,
            device_code=device,
            error=translator(request).gettext("The subscription runner is not running."),
        )
    if not signed_in:
        if expired:
            return _dialog(
                request,
                connection.preset,
                connection_id=connection_id,
                error=translator(request).gettext("The sign-in code expired. Start again."),
            )
        return _dialog(request, connection.preset, connection_id=connection_id, device_code=device)
    result = service.test_cli(session, connection_id, runner=runner)
    if result.ok:
        service.bind_defaults(session, connection, result.model)
    return _dialog(
        request,
        connection.preset,
        connection_id=connection_id,
        result=result,
        needs_profile=_needs_profile(session),
        suggest_roles=result.ok and _can_suggest_roles(session, connection.id),
        refresh_list=result.ok,
    )


def _test(session: Session, connection: AIConnection, client: httpx.Client | None, model: str = "") -> ProbeResult:
    result = service.test(session, connection.id, client=client, model=model or None)
    if result.ok:
        service.bind_defaults(session, connection, result.model, role_models=result.role_models)
    return result


@router.post("/connections/{connection_id}/test")
def retest_connection(
    request: Request,
    connection_id: int,
    session: Annotated[Session, Depends(get_session)],
    client: Annotated[httpx.Client | None, Depends(provider_client)],
    runner: Annotated[CliRunnerClient, Depends(cli_runner_client)],
    model: Annotated[str, Form()] = "",
    source: Annotated[str, Form()] = "",
) -> Response:
    """Test a saved connection again, for example after adding credit, keeping the model chosen when connecting.

    ``source=dialog`` comes from the new-connection dialog and gets the dialog back; otherwise the connection list is
    returned (an HTMX fragment), and a plain form post is redirected to the list page.
    """
    connection = session.get(AIConnection, connection_id)
    if connection is None or connection.kind not in {"api", "cli"}:
        raise HTTPException(404)
    if connection.kind == "cli":
        _require_codex_subscription()
        action = open_action(session, "connection_test", "button", ("connection", connection.id))
        with action_context(action.id):
            result = service.test_cli(session, connection_id, runner=runner)
        if result.ok:
            service.bind_defaults(session, connection, result.model)
    else:
        binding = session.get(RoleBinding, "reading")
        if binding is None or binding.connection_id != connection.id:
            binding = session.get(RoleBinding, "judging")
        if binding is not None and binding.connection_id == connection.id:
            chosen_model = binding.model
        else:
            chosen_model = model or connection.test_model or ""
        action = open_action(session, "connection_test", "button", ("connection", connection.id))
        with action_context(action.id):
            result = _test(session, connection, client, chosen_model)
    close_action(session, action.id, "finished")
    session.commit()
    if source == "dialog":
        return _dialog(
            request,
            connection.preset,
            label=connection.label,
            base_url=connection.base_url or "",
            model=model,
            result=result,
            connection_id=connection_id,
            needs_profile=_needs_profile(session),
            suggest_roles=result.ok and _can_suggest_roles(session, connection_id),
            refresh_list=result.ok,
            action_id=action.id,
        )
    if request.headers.get("HX-Request") != "true":
        return RedirectResponse("/connections", status_code=303)
    lines = _connection_lines(
        session, _titles(translator(request).gettext), current_test=result, connection_id=connection_id
    )
    return render(
        request,
        "connections/_list.html",
        lines=lines,
        result=result,
        result_connection_id=connection_id,
        action_id=action.id,
    )


def _device_code(url: str, code: str) -> DeviceCode | None:
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc or not code:
        return None
    return DeviceCode(url, code)


def _require_codex_subscription() -> None:
    if not codex_subscription_enabled():
        raise HTTPException(404)


def _can_suggest_roles(session: Session, connection_id: int) -> bool:
    connection = session.get(AIConnection, connection_id)
    return bool(
        connection is not None
        and connection.status == "working"
        and connection.cost_class in {"free", "subscription"}
        and any(
            (binding := session.get(RoleBinding, role)) is not None and binding.connection_id != connection_id
            for role in ROLES
        )
    )


@router.post("/connections/{connection_id}/use-for-roles")
def use_for_roles(connection_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Use a tested non-paid connection with its preset models for the two primary roles."""
    try:
        service.use_recommended_roles(session, connection_id)
    except ConnectionInvalid:
        raise HTTPException(422) from None
    return RedirectResponse("/connections/roles", status_code=303)


@router.post("/connections/{connection_id}/add-as-backup")
def add_as_backup(connection_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Add a tested non-paid connection as the recommended backup for each primary role."""
    try:
        service.add_recommended_backups(session, connection_id)
    except ConnectionInvalid:
        raise HTTPException(422) from None
    return RedirectResponse("/connections/roles", status_code=303)


@router.post("/connections/{connection_id}/roles/{role}/add-suggested-backup")
def add_suggested_backup(connection_id: int, role: str, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Add the named safe connection only to the role that paused for a limit."""
    suggestion = service.suggested_backup(session, role) if role in EDITABLE_ROLES else None
    if suggestion is None or suggestion.id != connection_id:
        raise HTTPException(422)
    service.add_recommended_backups(session, connection_id, (role,))
    return RedirectResponse("/status", status_code=303)


@router.post("/connections/{connection_id}/delete")
def delete_connection(
    request: Request, connection_id: int, session: Annotated[Session, Depends(get_session)]
) -> Response:
    """Delete a connection no role uses."""
    flash = [("info", translator(request).gettext("Connection deleted."))]
    try:
        service.delete(session, connection_id)
    except ConnectionInvalid as invalid:
        flash = [("error", render_message(invalid.message, translator(request)))]
    return _list_page(request, session, flash=flash)


def _working_connections(session: Session) -> list[AIConnection]:
    return list(
        session.scalars(
            select(AIConnection)
            .where(AIConnection.kind.in_(("api", "cli")), AIConnection.status == "working")
            .order_by(AIConnection.id)
        )
    )


def _model_options(connection: AIConnection, role: str, client: httpx.Client | None) -> list[dict[str, object]]:
    """Display-safe choices for a connection; each option carries its per-million prices."""
    recommended = service.default_model(connection.preset, role)
    recommended_id = recommended[0] if recommended else None
    preset = PRESETS[connection.preset]
    listed_ids: list[str] | None = None
    if preset.price_source == "table":
        try:
            listed_ids = OpenAICompatibleChat(
                preset.base_url or connection.base_url or "", connection.api_key or "", client=client, preset=preset
            ).list_models()
        except (httpx.HTTPError, ProviderUnavailable, ValueError):
            pass
    choices = choices_for_preset(connection.preset, client=client, listed_ids=listed_ids)
    return [_model_option(choice, choice.id == recommended_id) for choice in choices]


def _model_option(choice: ModelChoice, recommended: bool) -> dict[str, object]:
    prompt, completion = choice.prompt_price, choice.completion_price
    per_million = (
        (prompt * 1_000_000, completion * 1_000_000) if prompt is not None and completion is not None else None
    )
    # A compact, conservative reading estimate: 10k input tokens and 1k output tokens.
    paper_cost = prompt * 10_000 + completion * 1_000 if prompt is not None and completion is not None else None
    return {
        "id": choice.id,
        "name": choice.name,
        "description": choice.description,
        "recommended": recommended,
        "input_price": _money(per_million[0]) if per_million else None,
        "output_price": _money(per_million[1]) if per_million else None,
        "paper_cost": _money(paper_cost) if paper_cost is not None else None,
    }


def _money(value: Decimal) -> str:
    return f"{value:.4f}"


def _role_rows(
    request: Request, session: Session, working: list[AIConnection], client: httpx.Client | None = None
) -> list[dict[str, object]]:
    """One row per role: the saved binding, or the first working connection's recommended default."""
    role_titles = _role_titles(translator(request))
    titles = _titles(translator(request).gettext)
    rows: list[dict[str, object]] = []
    roles = [*ROLES, ANSWERING_ROLE]
    if session.get(RoleBinding, ANALYSIS_ROLE) is not None:
        roles.append(ANALYSIS_ROLE)
    for role in roles:
        binding = session.get(RoleBinding, role)
        if binding is not None:
            connection_id, model, evaluated = binding.connection_id, binding.model, bool(binding.evaluated)
        else:
            chosen = service.default_model(working[0].preset, role)
            connection_id, model, evaluated = working[0].id, *(chosen or ("", False))
        rows.append(
            {
                "role": role,
                "title": role_titles[role],
                "connection_id": connection_id,
                "model": model,
                "evaluated": evaluated,
                "uses_reading": role == ANSWERING_ROLE and binding is None,
                "model_options": _model_options(
                    next(item for item in working if item.id == connection_id), role, client
                ),
                "backups": [
                    {
                        "position": position,
                        "connection_id": connection.id,
                        "label": connection.label,
                        "title": titles[connection.preset],
                        "model": backup_model,
                        "allow_paid": allow_paid,
                        "cost_class": connection.cost_class,
                    }
                    for connection, backup_model, allow_paid, position in service.role_chain(session, role)[1:]
                ],
            }
        )
    return rows


def _roles_page(
    request: Request,
    session: Session,
    *,
    rows: list[dict[str, object]] | None = None,
    errors: dict[str, str] | None = None,
    status_code: int = 200,
    saved: bool = False,
    client: httpx.Client | None = None,
) -> Response:
    working = _working_connections(session)
    connections = list(
        session.scalars(select(AIConnection).where(AIConnection.kind.in_(("api", "cli"))).order_by(AIConnection.id))
    )
    titles = _titles(translator(request).gettext)
    role_rows = _role_rows(request, session, working, client) if rows is None and working else rows or []
    for row in role_rows:
        row.setdefault(
            "backups",
            [
                {
                    "position": position,
                    "connection_id": connection.id,
                    "label": connection.label,
                    "title": titles[connection.preset],
                    "model": backup_model,
                    "allow_paid": allow_paid,
                    "cost_class": connection.cost_class,
                }
                for connection, backup_model, allow_paid, position in service.role_chain(session, str(row["role"]))[1:]
            ],
        )
    return render(
        request,
        "connections_roles.html",
        status_code=status_code,
        show_nav=True,
        flash=[("info", translator(request).gettext("Model roles saved."))] if saved else [],
        working=[
            {"id": row.id, "label": row.label, "title": titles[row.preset], "cost_class": row.cost_class}
            for row in working
        ],
        connections=[
            {
                "id": row.id,
                "label": row.label,
                "title": titles[row.preset],
                "working": row.status == "working",
            }
            for row in connections
        ],
        rows=role_rows,
        errors=errors or {},
    )


@router.get("/connections/roles")
def roles_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    client: Annotated[httpx.Client | None, Depends(provider_client)],
) -> Response:
    """Show the reading and judging roles, pre-filled with the recommended models of their connections."""
    return _roles_page(request, session, client=client)


@router.get("/connections/roles/{role}/model")
def role_model(
    request: Request,
    role: str,
    session: Annotated[Session, Depends(get_session)],
    client: Annotated[httpx.Client | None, Depends(provider_client)],
) -> Response:
    """The model field of a role after its connection changed: that connection's recommended default."""
    backup = request.query_params.get("backup") == "1"
    raw = request.query_params.get("connection" if backup else f"{role}_connection", "")
    connection = session.get(AIConnection, int(raw)) if raw.isdigit() else None
    if role not in EDITABLE_ROLES or connection is None:
        raise HTTPException(404)
    chosen = service.default_model(connection.preset, role)
    model, evaluated = chosen or ("", False)
    return render(
        request,
        "connections/_role_model.html",
        role=role,
        model=model,
        evaluated=evaluated,
        backup=backup,
        model_options=_model_options(connection, role, client),
    )


@router.post("/connections/roles/{role}/backups")
async def add_role_backup(request: Request, role: str, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Append one tested connection to a role's fallback chain."""
    if role not in EDITABLE_ROLES:
        raise HTTPException(404)
    form = await request.form()
    raw_connection = str(form.get("connection", ""))
    connection_id = int(raw_connection) if raw_connection.isdigit() else 0
    working_ids = {connection.id for connection in _working_connections(session)}
    if connection_id not in working_ids:
        return _roles_page(
            request,
            session,
            errors={"form": translator(request).gettext("Choose a connection that passed its test.")},
            status_code=422,
        )
    connection = session.get(AIConnection, connection_id)
    try:
        service.add_backup(
            session,
            role,
            connection_id,
            str(form.get("model", "")),
            allow_paid=connection is not None
            and connection.cost_class not in {"free", "subscription"}
            and form.get("allow_paid") == "yes",
        )
    except ConnectionInvalid as invalid:
        return _roles_page(
            request, session, errors={"form": render_message(invalid.message, translator(request))}, status_code=422
        )
    return _roles_page(request, session)


@router.post("/connections/roles/{role}/backups/{position}/remove")
def remove_role_backup(
    role: str, position: int, request: Request, session: Annotated[Session, Depends(get_session)]
) -> Response:
    if role not in EDITABLE_ROLES:
        raise HTTPException(404)
    try:
        service.remove_backup(session, role, position)
    except ConnectionInvalid:
        raise HTTPException(404) from None
    return _roles_page(request, session)


@router.post("/connections/roles/{role}/backups/{position}/move")
async def move_role_backup(
    role: str, position: int, request: Request, session: Annotated[Session, Depends(get_session)]
) -> Response:
    if role not in EDITABLE_ROLES:
        raise HTTPException(404)
    form = await request.form()
    direction = -1 if form.get("direction") == "up" else 1
    service.move_backup(session, role, position, direction)
    return _roles_page(request, session)


@router.post("/connections/roles")
async def save_roles(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    client: Annotated[httpx.Client | None, Depends(provider_client)],
) -> Response:
    """Bind each role to its connection and model; nothing is saved when any row is invalid."""
    form = await request.form()
    working = _working_connections(session)
    rows: list[dict[str, object]] = []
    errors: dict[str, str] = {}
    gettext = translator(request).gettext
    role_titles = _role_titles(translator(request))
    wanted = list(ROLES)
    # A form without the answering row keeps its binding; with "use paper reading" ticked it drops the binding.
    drop_answering = form.get(f"{ANSWERING_ROLE}_use_reading") == "yes"
    if f"{ANSWERING_ROLE}_connection" in form:
        wanted.append(ANSWERING_ROLE)
    if session.get(RoleBinding, ANALYSIS_ROLE) is not None:
        wanted.append(ANALYSIS_ROLE)
    for role in wanted:
        if role == ANSWERING_ROLE and drop_answering:
            continue
        raw_connection = str(form.get(f"{role}_connection", ""))
        raw_model = str(form.get(f"{role}_model", "")).strip() or str(form.get(f"{role}_suggested_model", ""))
        connection_id = int(raw_connection) if raw_connection.isdigit() else 0
        rows.append(
            {"role": role, "title": role_titles[role], "connection_id": connection_id, "model": raw_model.strip()}
        )
        if connection_id not in {row.id for row in working}:
            errors[role] = gettext("Choose a connection that passed its test.")
        elif not raw_model.strip():
            errors[role] = gettext("Enter the model name, for example the one suggested for this connection.")
    if errors:
        return _roles_page(
            request,
            session,
            rows=_with_evaluated(session, _keep_reading_row(request, session, working, rows, drop_answering)),
            errors=errors,
            status_code=422,
            client=client,
        )
    try:
        if drop_answering:
            service.drop_answering_binding(session, commit=False)
        for row in rows:
            service.bind_role(
                session, str(row["role"]), int(str(row["connection_id"])), str(row["model"]), commit=False
            )
        session.commit()
    except ConnectionInvalid as invalid:
        session.rollback()
        return _roles_page(
            request,
            session,
            rows=_with_evaluated(session, _keep_reading_row(request, session, working, rows, drop_answering)),
            errors={"form": render_message(invalid.message, translator(request))},
            status_code=422,
        )
    return _roles_page(request, session, saved=True, client=client)


def _keep_reading_row(
    request: Request, session: Session, working: list[AIConnection], rows: list[dict[str, object]], drop: bool
) -> list[dict[str, object]]:
    """Add the answering row back, marked as using paper reading, when a rejected save asked to drop its binding."""
    if drop:
        saved = next(row for row in _role_rows(request, session, working) if row["role"] == ANSWERING_ROLE)
        rows.append({**saved, "uses_reading": True})
    return rows


def _with_evaluated(session: Session, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Mark each submitted row evaluated exactly as saving it would."""
    for row in rows:
        connection = session.get(AIConnection, int(str(row["connection_id"])))
        chosen = service.default_model(connection.preset, str(row["role"])) if connection is not None else None
        row["evaluated"] = chosen is not None and chosen[0] == row["model"] and chosen[1]
    return rows


@router.post("/connections/roles/analysis/remove")
def remove_analysis_override(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Use the judging model for analysis decisions too."""
    service.drop_analysis_override(session)
    return _roles_page(request, session)
