"""Research-claims routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Claim, Researcher
from arxiv_scrubber.domain.errors import ClaimInvalid
from arxiv_scrubber.services.claims import DISCLOSURE_MESSAGE, add_claim, delete_claim, edit_claim
from arxiv_scrubber.web.deps import get_session, require_researcher
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.templating import render, translator

router = APIRouter()


@router.get("/claims")
def claims_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    researcher: Annotated[Researcher, Depends(require_researcher)],
) -> Response:
    """Show live claims and the new-claim form."""
    return _page(request, session, researcher)


@router.post("/claims")
def add_claim_page(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    researcher: Annotated[Researcher, Depends(require_researcher)],
    text: Annotated[str, Form()] = "",
    disclosure_ack: Annotated[str | None, Form()] = None,
) -> Response:
    """Add a manually entered claim after the first-claim disclosure."""
    _ = translator(request).gettext
    try:
        add_claim(session, text, disclosure_acknowledged=disclosure_ack == "yes")
        session.commit()
    except ClaimInvalid as error:
        session.rollback()
        return _page(
            request,
            session,
            researcher,
            status_code=422,
            values={"text": text},
            errors={"text": render_message(error.message, translator(request))},
        )
    return _page(request, session, researcher, flash=[("info", _("Research claim saved"))])


@router.post("/claims/{claim_id}")
def edit_claim_page(
    claim_id: int,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    researcher: Annotated[Researcher, Depends(require_researcher)],
    text: Annotated[str, Form()] = "",
) -> Response:
    """Edit a claim and make its existing verdicts out of date."""
    try:
        stale = edit_claim(session, claim_id, text)
        session.commit()
    except ClaimInvalid as error:
        session.rollback()
        return _page(
            request,
            session,
            researcher,
            status_code=422,
            values={f"claim-{claim_id}": text},
            errors={f"claim-{claim_id}": render_message(error.message, translator(request))},
        )
    except LookupError as error:
        raise HTTPException(status_code=404) from error
    return _page(request, session, researcher, flash=[("info", _stale_message(request, stale, deleted=False))])


@router.post("/claims/{claim_id}/delete")
def delete_claim_page(
    claim_id: int,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    researcher: Annotated[Researcher, Depends(require_researcher)],
) -> Response:
    """Soft-delete a claim and make its existing verdicts out of date."""
    try:
        stale = delete_claim(session, claim_id)
        session.commit()
    except LookupError as error:
        raise HTTPException(status_code=404) from error
    return _page(request, session, researcher, flash=[("info", _stale_message(request, stale, deleted=True))])


def _page(
    request: Request,
    session: Session,
    researcher: Researcher,
    *,
    status_code: int = 200,
    values: dict[str, str] | None = None,
    errors: dict[str, str] | None = None,
    flash: list[tuple[str, str]] | None = None,
) -> Response:
    claims = session.scalars(select(Claim).where(Claim.deleted_at.is_(None)).order_by(Claim.id)).all()
    return render(
        request,
        "claims.html",
        status_code=status_code,
        show_nav=True,
        claims=claims,
        disclosure_needed=researcher.claims_disclosure_ack_at is None,
        disclosure_message=render_message(DISCLOSURE_MESSAGE, translator(request)),
        values=values or {},
        errors=errors or {},
        flash=flash or [],
    )


def _stale_message(request: Request, stale: int, *, deleted: bool) -> str:
    ngettext = translator(request).ngettext
    if deleted:
        message = ngettext(
            "Research claim deleted; %(count)s verdict became out of date.",
            "Research claim deleted; %(count)s verdicts became out of date.",
            stale,
        )
    else:
        message = ngettext(
            "Research claim saved; %(count)s verdict became out of date.",
            "Research claim saved; %(count)s verdicts became out of date.",
            stale,
        )
    return message % {"count": stale}
