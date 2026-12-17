"""Shared spend-confirmation fragment for paid start routes."""

from __future__ import annotations

from collections.abc import Mapping

from fastapi import Request, Response

from arxiv_scrubber.adapters.store.models import Setting
from arxiv_scrubber.services.estimates import Estimate, needs_confirmation
from arxiv_scrubber.web.templating import render


def spend_confirmation(
    request: Request,
    estimate: Estimate,
    action: str,
    fields: Mapping[str, str] | None = None,
    *,
    changed: bool = False,
    indicator: str | None = None,
) -> Response:
    """Render the deliberate confirmation step without starting work.

    For an HTMX request the confirm form posts the same way, replacing the dialog with the result fragment.
    """
    return render(
        request,
        "components/spend_confirmation.html",
        estimate=estimate,
        action=action,
        fields=fields or {},
        changed=changed,
        htmx=request.headers.get("HX-Request") == "true",
        indicator=indicator,
    )


def confirmation_required(
    request: Request,
    estimate: Estimate,
    settings: Setting,
    action: str,
    *,
    confirmed: str,
    confirmed_upper: str,
    confirmed_shortfall: str,
    fields: Mapping[str, str] | None = None,
    indicator: str | None = None,
) -> Response | None:
    """Return a confirmation fragment unless this exact or cheaper estimate was confirmed."""
    price_was_unknown = confirmed_upper == "unknown"
    try:
        previous_upper = None if price_was_unknown else int(confirmed_upper)
    except ValueError:
        previous_upper = -1
    if confirmed != "1" or (previous_upper is not None and previous_upper < 0):
        if needs_confirmation(estimate, settings):
            return spend_confirmation(request, estimate, action, fields, indicator=indicator)
        return None

    current_upper = estimate.high_micros
    if previous_upper is None:
        changed = current_upper is not None
    else:
        changed = (
            current_upper is None
            or current_upper > previous_upper
            or (
                estimate.budget_left_micros is not None
                and current_upper > estimate.budget_left_micros
                and confirmed_shortfall != "1"
            )
        )
    if changed:
        return spend_confirmation(request, estimate, action, fields, changed=True, indicator=indicator)
    return None
