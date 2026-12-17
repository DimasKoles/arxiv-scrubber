"""Draft upload, per-draft consent, status polling and claim confirmation (SCR-08)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated, Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import RedirectResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import Draft, Proposal, Researcher, Setting
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.errors import ClaimInvalid, DraftInvalid, ProfileInvalid
from arxiv_scrubber.services.actions import latest_action_id
from arxiv_scrubber.services.claims import DISCLOSURE_MESSAGE
from arxiv_scrubber.services.drafts import (
    ConsentTarget,
    confirm_proposals,
    consent_given,
    consent_target,
    delete_draft,
    give_consent,
    save_upload,
)
from arxiv_scrubber.services.estimates import estimate
from arxiv_scrubber.services.profile import METHODS_DISCLOSURE_MESSAGE
from arxiv_scrubber.web.confirmation import confirmation_required
from arxiv_scrubber.web.deps import get_config, get_session, method_edits, require_researcher
from arxiv_scrubber.web.messages import render_message
from arxiv_scrubber.web.model_notice import model_notice
from arxiv_scrubber.web.settings import load_settings
from arxiv_scrubber.web.templating import render, translator

router = APIRouter(dependencies=[Depends(require_researcher)])

_CHUNK = 1024 * 1024
_RUNNING = {"queued", "extracting"}


def _render_target(request: Request, target: ConsentTarget | None) -> dict[str, object] | None:
    if target is None:
        return None
    return {
        "connection_id": target.connection_id,
        "label": target.label,
        "policy": render_message(target.policy, translator(request)),
    }


def _provider(session: Session) -> str | None:
    settings = session.get(Setting, 1)
    host = urlsplit(settings.provider_base_url or "").hostname if settings is not None else None
    return host or None


def _chunks(upload: UploadFile) -> Iterator[bytes]:
    while chunk := upload.file.read(_CHUNK):
        yield chunk


def _list_page(
    request: Request, session: Session, *, status_code: int = 200, errors: dict[str, str] | None = None
) -> Response:
    drafts = list(session.scalars(select(Draft).order_by(Draft.id.desc())))
    return render(
        request,
        "drafts.html",
        status_code=status_code,
        show_nav=True,
        drafts=drafts,
        errors=errors or {},
        model_notice=model_notice(request, session, "drafts", "extract"),
    )


def _detail_context(request: Request, session: Session, draft: Draft) -> dict[str, Any]:
    proposals = list(
        session.scalars(
            select(Proposal).where(Proposal.draft_id == draft.id, Proposal.status == "proposed").order_by(Proposal.id)
        )
    )
    researcher = session.get(Researcher, 1)
    return {
        "draft": draft,
        "action_id": latest_action_id(session, "draft_extraction", "draft", draft.id),
        "proposals": proposals,
        "running": draft.status in _RUNNING,
        "provider": _provider(session),
        "consent_needed": draft.status == "stored",
        "consent_given": consent_given(session, draft),
        "target": _render_target(request, consent_target(session)),
        "disclosure_needed": researcher is not None and researcher.claims_disclosure_ack_at is None,
        "disclosure_message": render_message(DISCLOSURE_MESSAGE, translator(request)),
        "methods_disclosure_needed": researcher is not None
        and researcher.methods_disclosure_ack_at is None
        and any(proposal.kind == "method" for proposal in proposals),
        "methods_disclosure_message": render_message(METHODS_DISCLOSURE_MESSAGE, translator(request)),
    }


def _detail_page(
    request: Request,
    session: Session,
    draft: Draft,
    *,
    status_code: int = 200,
    errors: dict[str, str] | None = None,
    edits: dict[int, str] | None = None,
    flash: list[tuple[str, str]] | None = None,
) -> Response:
    return render(
        request,
        "drafts_detail.html",
        status_code=status_code,
        show_nav=True,
        errors=errors or {},
        edits=edits or {},
        flash=flash or [],
        **_detail_context(request, session, draft),
    )


def _get_draft(session: Session, draft_id: int) -> Draft:
    draft = session.get(Draft, draft_id)
    if draft is None:
        raise HTTPException(status_code=404)
    return draft


@router.get("/drafts")
def drafts_page(request: Request, session: Annotated[Session, Depends(get_session)]) -> Response:
    """List drafts with their status and consent, and show the upload form."""
    return _list_page(request, session)


@router.post("/drafts")
def upload_draft(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    config: Annotated[AppConfig, Depends(get_config)],
    file: UploadFile,
) -> Response:
    """Store an uploaded PDF without consent and open its page."""
    try:
        draft = save_upload(session, config.data_dir, file.filename or "", _chunks(file), now=datetime.now(UTC))
    except DraftInvalid as error:
        session.rollback()
        return _list_page(
            request, session, status_code=422, errors={"file": render_message(error.message, translator(request))}
        )
    session.commit()
    return RedirectResponse(f"/drafts/{draft.id}", status_code=303)


@router.get("/drafts/{draft_id}")
def draft_page(request: Request, draft_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Render a draft's status and proposals, or the small polling fragment for HTMX."""
    draft = _get_draft(session, draft_id)
    if request.headers.get("HX-Request"):
        return render(request, "drafts_status.html", **_detail_context(request, session, draft))
    return _detail_page(request, session, draft)


@router.post("/drafts/{draft_id}/consent")
def consent_page(
    request: Request,
    draft_id: int,
    session: Annotated[Session, Depends(get_session)],
    confirm: Annotated[str, Form()] = "",
    confirmed: Annotated[str, Form()] = "",
    confirmed_upper: Annotated[str, Form()] = "",
    confirmed_shortfall: Annotated[str, Form()] = "",
) -> Response:
    """Record consent to send this draft to the provider and queue extraction."""
    draft = _get_draft(session, draft_id)
    if confirm != "yes":
        return _detail_page(
            request,
            session,
            draft,
            status_code=422,
            errors={"consent": translator(request).gettext("Confirm to send this draft.")},
        )
    planned = estimate(session, "draft_extraction", now=datetime.now(UTC))
    if response := confirmation_required(
        request,
        planned,
        load_settings(session),
        f"/drafts/{draft_id}/consent",
        confirmed=confirmed,
        confirmed_upper=confirmed_upper,
        confirmed_shortfall=confirmed_shortfall,
        fields={"confirm": confirm},
    ):
        return response
    give_consent(session, draft_id, now=datetime.now(UTC))
    session.commit()
    return RedirectResponse(f"/drafts/{draft_id}", status_code=303)


@router.post("/drafts/{draft_id}/confirm")
async def confirm_page(request: Request, draft_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Add the selected proposed claims to the claim list and the selected methods to the profile."""
    draft = _get_draft(session, draft_id)
    form = await request.form()
    proposal_ids = [
        int(value) for value in form.getlist("proposal_ids[]") if isinstance(value, str) and value.isdigit()
    ]
    edits = method_edits(form)
    chosen_methods = session.scalars(
        select(Proposal.id).where(Proposal.id.in_(proposal_ids), Proposal.kind == "method")
    ).all()
    try:
        added = confirm_proposals(
            session,
            draft_id,
            proposal_ids,
            disclosure_acknowledged=form.get("disclosure_ack") == "yes",
            methods_disclosure_acknowledged=form.get("methods_disclosure_ack") == "yes",
            edited_methods=edits,
        )
        session.commit()
    except (DraftInvalid, ClaimInvalid, ProfileInvalid) as error:
        session.rollback()
        return _detail_page(
            request,
            session,
            draft,
            status_code=422,
            errors={"proposals": render_message(error.message, translator(request))},
            edits=edits,
        )
    translations = translator(request)
    if chosen_methods:
        message = translations.ngettext(
            "%(count)s method added to your profile", "%(count)s methods added to your profile", added
        ) % {"count": added}
    else:
        message = translations.ngettext("%(count)s research claim added", "%(count)s research claims added", added) % {
            "count": added
        }
    return _detail_page(request, session, draft, flash=[("info", message)])


@router.post("/drafts/{draft_id}/delete")
def delete_page(draft_id: int, session: Annotated[Session, Depends(get_session)]) -> Response:
    """Delete a draft together with its stored file."""
    _get_draft(session, draft_id)
    delete_draft(session, draft_id)
    session.commit()
    return RedirectResponse("/drafts", status_code=303)
