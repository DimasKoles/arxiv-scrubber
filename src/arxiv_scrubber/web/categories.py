"""Category picker view model and the "update the category list from arXiv" pages."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any

from babel.support import Translations
from fastapi import APIRouter, Depends, Form, Request, Response
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable
from arxiv_scrubber.adapters.arxiv.taxonomy import MIN_ENTRIES, fetch_taxonomy_page, parse_taxonomy_page
from arxiv_scrubber.domain.taxonomy import CUSTOM_GROUP, TaxonomyEntry, clean_entry
from arxiv_scrubber.services.categories import (
    CategoryRow,
    apply_sync,
    last_sync,
    list_categories,
    plan_sync,
    profile_codes,
)
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import _
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

# English group names of the arXiv taxonomy; Babel extracts these, translated names are looked up by English name.
GROUP_NAMES = (
    _("Astrophysics"),
    _("Computer Science"),
    _("Condensed Matter"),
    _("Economics"),
    _("Electrical Engineering and Systems Science"),
    _("General Relativity and Quantum Cosmology"),
    _("High Energy Physics - Experiment"),
    _("High Energy Physics - Lattice"),
    _("High Energy Physics - Phenomenology"),
    _("High Energy Physics - Theory"),
    _("Mathematical Physics"),
    _("Mathematics"),
    _("Nonlinear Sciences"),
    _("Nuclear Experiment"),
    _("Nuclear Theory"),
    _("Physics"),
    _("Quantitative Biology"),
    _("Quantitative Finance"),
    _("Quantum Physics"),
    _("Statistics"),
    _("Other / custom"),
)


@dataclass(frozen=True)
class PickerRow:
    code: str
    label: str
    search: str
    checked: bool
    disabled: bool
    unlisted: bool
    removable: bool


@dataclass(frozen=True)
class PickerGroup:
    label: str
    rows: list[PickerRow]
    selected: int
    open: bool


def category_label(row: CategoryRow) -> str:
    """The row text: the official English name followed by the code."""
    return row.code if row.name == row.code else f"{row.name} ({row.code})"


def build_picker(
    session: Session,
    translations: Translations,
    selected: Iterable[str],
    disabled: Iterable[str] = (),
) -> list[PickerGroup]:
    """Group the catalogue for one picker; group names are translated, category names stay in English."""
    chosen = set(selected)
    blocked = set(disabled)
    in_use = profile_codes(session)
    grouped: dict[str, list[PickerRow]] = defaultdict(list)
    for row in list_categories(session, chosen | blocked):
        label = category_label(row)
        grouped[row.group].append(
            PickerRow(
                code=row.code,
                label=label,
                search=label.casefold(),
                checked=row.code in chosen and row.code not in blocked,
                disabled=row.code in blocked,
                unlisted=not row.listed,
                removable=row.removable and row.code not in in_use and row.code not in chosen | blocked,
            )
        )
    groups = [
        PickerGroup(
            label=translations.gettext(name) if name in GROUP_NAMES else name,
            rows=rows,
            selected=sum(row.checked for row in rows),
            open=any(row.checked for row in rows),
        )
        for name, rows in grouped.items()
    ]
    # The custom group goes last, the others follow the translated alphabetical order.
    custom_label = translations.gettext(CUSTOM_GROUP)
    return sorted(groups, key=lambda group: (group.label == custom_label, group.label.casefold()))


def _parse_time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def _fetched_entries(payload: str) -> list[TaxonomyEntry]:
    """Re-validate the entries the preview carried; the form is as untrusted as the arXiv page itself."""
    try:
        raw = json.loads(payload)
        entries = [clean_entry(str(item[0]), str(item[1]), str(item[2])) for item in raw]
    except (ValueError, TypeError, IndexError, KeyError):
        return []
    valid = {entry.code: entry for entry in entries if entry is not None}
    return list(valid.values()) if len(valid) >= MIN_ENTRIES else []


@router.post("/profile/categories/sync")
def sync_preview(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Fetch arXiv's taxonomy and show what would change; nothing is stored yet."""
    fetcher = getattr(request.app.state, "taxonomy_fetcher", fetch_taxonomy_page)
    htmx = request.headers.get("HX-Request") == "true"
    error = None
    diff = None
    payload = ""
    fetched: list[TaxonomyEntry] = []
    try:
        fetched = parse_taxonomy_page(fetcher())
        diff = plan_sync(session, fetched)
        payload = json.dumps([[entry.code, entry.name, entry.group] for entry in fetched], ensure_ascii=False)
    except ArxivUnavailable:
        error = translator(request).gettext(
            "arXiv could not be reached or its category page could not be read. Try again later."
        )
    if diff is not None and diff.empty:
        apply_sync(session, fetched)  # nothing to review: only the time of this check is recorded
        session.commit()
    context: dict[str, Any] = {
        "show_nav": True,
        "diff": diff,
        "payload": payload,
        "error": error,
        "applied": False,
        "used": profile_codes(session),
        "synced_at": _parse_time(last_sync(session)),
    }
    if not htmx:
        return render(request, "category_sync.html", status_code=200 if error is None else 502, **context)
    # htmx swaps only 2xx answers, and an unreachable arXiv must show its notice, so the error is a 200 here.
    response = render(
        request,
        "category_sync_fragment.html",
        up_to_date_message=translator(request).ngettext(
            "The category list is up to date: %(count)s category, matching arXiv.",
            "The category list is up to date: %(count)s categories, matching arXiv.",
            len(fetched),
        )
        % {"count": len(fetched)},
        **context,
    )
    if diff is not None and not diff.empty:
        response.headers["HX-Retarget"] = "#category-sync-result"
        response.headers["HX-Reswap"] = "innerHTML"
    return response


@router.post("/profile/categories/sync/apply")
def sync_apply(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    payload: Annotated[str, Form()] = "",
) -> Response:
    """Apply the previewed taxonomy; profile categories that arXiv dropped stay and are only marked."""
    fetched = _fetched_entries(payload)
    if not fetched:
        return render(
            request,
            "category_sync.html",
            status_code=400,
            show_nav=True,
            diff=None,
            payload="",
            error=translator(request).gettext(
                "The category list to apply is missing or invalid. Start the update again."
            ),
            applied=False,
            used=set(),
            synced_at=_parse_time(last_sync(session)),
        )
    diff = apply_sync(session, fetched)
    session.commit()
    return render(
        request,
        "category_sync.html",
        show_nav=True,
        diff=diff,
        payload="",
        error=None,
        applied=True,
        used=profile_codes(session),
        synced_at=_parse_time(last_sync(session)),
    )
