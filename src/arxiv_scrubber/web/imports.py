"""Own-paper import form, progress polling, and proposal confirmation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Import, ImportItem, Proposal, Researcher
from arxiv_scrubber.domain.errors import ClaimInvalid, ImportInvalid, ProfileInvalid
from arxiv_scrubber.services.actions import latest_action_id
from arxiv_scrubber.services.claims import DISCLOSURE_MESSAGE
from arxiv_scrubber.services.estimates import estimate
from arxiv_scrubber.services.imports import confirm_proposals, start_import
from arxiv_scrubber.services.profile import METHODS_DISCLOSURE_MESSAGE
from arxiv_scrubber.web.confirmation import confirmation_required
from arxiv_scrubber.web.deps import get_session, method_edits, require_researcher
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.settings import load_settings
from arxiv_scrubber.web.templating import render, translator

router = APIRouter()


@router.get("/imports/new")
def import_form(request: Request, _: Annotated[Researcher, Depends(require_researcher)]) -> Response:
    """Show the identifier form."""
    return render(request, "imports.html", show_nav=True, values={"arxiv_ids": ""}, errors={})


@router.post("/imports")
def create_import(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    _: Annotated[Researcher, Depends(require_researcher)],
    arxiv_ids: Annotated[str, Form()] = "",
    confirmed: Annotated[str, Form()] = "",
    confirmed_upper: Annotated[str, Form()] = "",
    confirmed_shortfall: Annotated[str, Form()] = "",
) -> Response:
    """Start an import of the entered identifiers and send the Researcher to its result."""
    planned = estimate(session, "import", now=datetime.now(UTC), units=max(1, len(arxiv_ids.replace(",", " ").split())))
    if response := confirmation_required(
        request,
        planned,
        load_settings(session),
        "/imports",
        confirmed=confirmed,
        confirmed_upper=confirmed_upper,
        confirmed_shortfall=confirmed_shortfall,
        fields={"arxiv_ids": arxiv_ids},
    ):
        return response
    try:
        created = start_import(session, arxiv_ids, now=datetime.now(UTC))
    except ImportInvalid as error:
        return render(
            request,
            "imports.html",
            status_code=422,
            show_nav=True,
            values={"arxiv_ids": arxiv_ids},
            errors={"arxiv_ids": render_message(error.message, translator(request))},
        )
    session.commit()
    return RedirectResponse(f"/imports/{created.id}", status_code=303)


@router.get("/imports/{import_id}")
def import_result(
    request: Request,
    import_id: int,
    session: Annotated[Session, Depends(get_session)],
    researcher: Annotated[Researcher, Depends(require_researcher)],
) -> Response:
    """Render an import or, for HTMX, its polling fragment."""
    return _result(request, session, researcher, import_id)


@router.post("/imports/{import_id}/confirm")
async def confirm_import(
    request: Request,
    import_id: int,
    session: Annotated[Session, Depends(get_session)],
    researcher: Annotated[Researcher, Depends(require_researcher)],
    proposal_ids: Annotated[list[int] | None, Form(alias="proposal_ids[]")] = None,
    disclosure_ack: Annotated[str | None, Form()] = None,
    methods_disclosure_ack: Annotated[str | None, Form()] = None,
) -> Response:
    """Add the confirmed proposals; ask for the claim and methods disclosures first when they are still needed."""
    if session.get(Import, import_id) is None:
        raise HTTPException(status_code=404)
    edits = method_edits(await request.form())
    try:
        added = confirm_proposals(
            session,
            import_id,
            proposal_ids or [],
            disclosure_acknowledged=disclosure_ack == "yes",
            methods_disclosure_acknowledged=methods_disclosure_ack == "yes",
            edited_methods=edits,
        )
        session.commit()
    except (ClaimInvalid, ProfileInvalid) as error:
        session.rollback()
        return _result(
            request,
            session,
            researcher,
            import_id,
            status_code=422,
            selected=set(proposal_ids or []),
            edits=edits,
            flash=[("error", render_message(error.message, translator(request)))],
        )
    return _result(
        request,
        session,
        researcher,
        import_id,
        flash=[
            (
                "info",
                translator(request).ngettext(
                    "Added %(count)s method to your profile.", "Added %(count)s methods to your profile.", added
                )
                % {"count": added},
            )
        ],
    )


def _result(
    request: Request,
    session: Session,
    researcher: Researcher,
    import_id: int,
    *,
    status_code: int = 200,
    selected: set[int] | None = None,
    edits: dict[int, str] | None = None,
    flash: list[tuple[str, str]] | None = None,
) -> Response:
    record = session.get(Import, import_id)
    if record is None:
        raise HTTPException(status_code=404)
    items = list(session.scalars(select(ImportItem).where(ImportItem.import_id == import_id).order_by(ImportItem.id)))
    proposals = list(
        session.scalars(
            select(Proposal).where(Proposal.import_id == import_id, Proposal.status == "proposed").order_by(Proposal.id)
        )
    )
    context = {
        "record": record,
        "items": items,
        "progress_done": sum(item.status in {"done", "not_found", "budget_reached"} for item in items),
        "not_found": [item.arxiv_id for item in items if item.status == "not_found"],
        "proposals": {item.arxiv_id: [p for p in proposals if p.arxiv_id == item.arxiv_id] for item in items},
        "running": record.status in {"queued", "running"},
        "selected": selected or set(),
        "edits": edits or {},
        "disclosure_needed": researcher.claims_disclosure_ack_at is None
        and any(proposal.kind == "claim" for proposal in proposals),
        "disclosure_message": render_message(DISCLOSURE_MESSAGE, translator(request)),
        "methods_disclosure_needed": researcher.methods_disclosure_ack_at is None
        and any(proposal.kind == "method" for proposal in proposals),
        "methods_disclosure_message": render_message(METHODS_DISCLOSURE_MESSAGE, translator(request)),
        "flash": flash or [],
        "action_id": latest_action_id(session, "import", "import", import_id),
    }
    if request.headers.get("HX-Request"):
        return render(request, "imports_status.html", status_code=status_code, **context)
    return render(request, "imports_result.html", status_code=status_code, show_nav=True, **context)
