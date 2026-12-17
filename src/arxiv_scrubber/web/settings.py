"""Settings page: daily budget controls; models live on the connections pages."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, Response
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.domain.budget import micros_to_usd, usd_to_micros
from arxiv_scrubber.services.budget import committed_micros, free_call_count
from arxiv_scrubber.services.review import uses_only_free_connections
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

_MAX_BUDGET_USD = Decimal("1000000")


def load_settings(session: Session) -> Setting:
    """Return the single settings row, which setup always creates."""
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")
    return settings


def mask_key(key: str | None) -> str:
    """Show the first 3 and last 4 characters of an API key; short keys are fully hidden."""
    if not key:
        return ""
    if len(key) <= 8:
        return "…"
    return f"{key[:3]}…{key[-4:]}"


def _parse_budget(raw: str) -> Decimal | None:
    try:
        amount = Decimal(raw.strip())
    except InvalidOperation:
        return None
    if not amount.is_finite() or amount < 0 or amount > _MAX_BUDGET_USD:
        return None
    return amount


def _format_amount(micros: int) -> str:
    return format(micros_to_usd(micros), "f").rstrip("0").rstrip(".") or "0"


def _validate(request: Request, settings: Setting, values: dict[str, str]) -> tuple[dict[str, str], dict[str, object]]:
    """Return field errors and the parsed column values."""
    _ = translator(request).gettext
    errors: dict[str, str] = {}
    parsed: dict[str, object] = {}
    budget = _parse_budget(values["daily_budget_usd"])
    if budget is None:
        errors["daily_budget_usd"] = _("Enter a budget in USD of zero or more, for example 2.00.")
    else:
        parsed["daily_budget_micros"] = usd_to_micros(budget)
    question_limit = _parse_budget(values["question_limit_usd"])
    if question_limit is None:
        errors["question_limit_usd"] = _("Enter a question limit in USD from zero to the daily budget.")
    else:
        question_limit_micros = usd_to_micros(question_limit)
        if (
            budget is not None
            and question_limit_micros > usd_to_micros(budget)
            and question_limit_micros != settings.question_limit_micros
        ):
            errors["question_limit_usd"] = _("Enter a question limit in USD from zero to the daily budget.")
        else:
            parsed["question_limit_micros"] = question_limit_micros
    threshold_raw = values["confirm_threshold"].strip()
    if not threshold_raw:
        parsed["confirm_threshold_micros"] = None
    else:
        threshold = _parse_budget(threshold_raw)
        if threshold is None:
            errors["confirm_threshold"] = _(
                "The threshold must be zero or a positive amount; zero means every paid action asks for confirmation."
            )
        else:
            parsed["confirm_threshold_micros"] = usd_to_micros(threshold)
    parsed["explanations_follow_ui"] = 1 if values["explanations_follow_ui"] else 0
    return errors, parsed


def _form_values(settings: Setting) -> dict[str, str]:
    threshold_micros = settings.confirm_threshold_micros
    return {
        "daily_budget_usd": f"{micros_to_usd(settings.daily_budget_micros):.2f}",
        "question_limit_usd": f"{micros_to_usd(settings.question_limit_micros):.2f}",
        "confirm_threshold": _format_amount(
            threshold_micros if threshold_micros is not None else settings.daily_budget_micros // 4
        ),
        "explanations_follow_ui": "on" if settings.explanations_follow_ui else "",
    }


def _page(
    request: Request,
    session: Session,
    settings: Setting,
    values: dict[str, str],
    errors: dict[str, str],
    *,
    status_code: int = 200,
    saved: bool = False,
) -> Response:
    today = datetime.now(UTC).date().isoformat()
    return render(
        request,
        "settings.html",
        status_code=status_code,
        show_nav=True,
        flash=[("info", translator(request).gettext("Settings saved."))] if saved else [],
        values=values,
        errors=errors,
        spent_usd=micros_to_usd(committed_micros(session, today)),
        budget_usd=micros_to_usd(settings.daily_budget_micros),
        question_spent_usd=micros_to_usd(committed_micros(session, today, stage="answer")),
        question_limit_usd=micros_to_usd(settings.question_limit_micros),
        free_only=uses_only_free_connections(session),
        free_requests=free_call_count(session, today),
    )


@router.get("/settings")
def settings_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Show the budget form."""
    settings = load_settings(session)
    return _page(request, session, settings, _form_values(settings), {})


@router.post("/settings")
def save_settings(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    daily_budget_usd: Annotated[str, Form()] = "",
    question_limit_usd: Annotated[str, Form()] = "",
    confirm_threshold: Annotated[str, Form()] = "",
    explanations_follow_ui: Annotated[str, Form()] = "",
) -> Response:
    """Validate and save the budget settings."""
    settings = load_settings(session)
    values = {
        "daily_budget_usd": daily_budget_usd,
        "question_limit_usd": question_limit_usd,
        "confirm_threshold": confirm_threshold,
        "explanations_follow_ui": "on" if explanations_follow_ui else "",
    }
    errors, parsed = _validate(request, settings, values)
    if errors:
        if "confirm_threshold" in errors:
            values["confirm_threshold"] = _form_values(settings)["confirm_threshold"]
        return _page(request, session, settings, values, errors, status_code=422)
    for column, value in parsed.items():
        setattr(settings, column, value)
    settings.updated_at = utcnow_iso()
    session.commit()
    return _page(request, session, settings, _form_values(settings), {}, saved=True)
