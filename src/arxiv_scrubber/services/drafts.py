"""Draft uploads, per-draft per-connection consent, and claim extraction.

A draft is stored locally on upload and never sent to a model provider before the researcher consents to send
that draft through the connection the reading role is bound to; ``extract_draft`` re-checks the consent before
any call, so rebinding the role makes the draft wait for a new consent (AC-07, AC-17).
"""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.llm.client import ModelOutputInvalid, PriceUnknown, ProviderUnavailable
from arxiv_scrubber.adapters.llm.factory import model_for
from arxiv_scrubber.adapters.llm.presets import PRESETS
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import AIConnection, Draft, DraftConsent, Proposal, RoleBinding, Setting
from arxiv_scrubber.adapters.text.extract import UnreadableDocument, pdf_to_text
from arxiv_scrubber.domain.composition import CompositionKind
from arxiv_scrubber.domain.errors import DraftInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.services.actions import action_context, open_action
from arxiv_scrubber.services.budget import BudgetReached, paid_call
from arxiv_scrubber.services.claims import add_claim
from arxiv_scrubber.services.profile import add_methods, profile_methods
from arxiv_scrubber.services.prompts import DRAFT_EXTRACT_SYSTEM, extract_user

_LOG = logging.getLogger("arxiv_scrubber")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_MAX_TOKENS = 1500
_MAX_CLAIM_CHARS = 500
_MAX_METHOD_CHARS = 200
_MAGIC = b"%PDF-"
_GENERIC_POLICY = Message("draft.policy.generic")
_DATA_POLICY_NOTES = {
    "connection.policy.openrouter_free": Message("draft.policy.openrouter_free"),
    "connection.policy.gemini": Message("draft.policy.gemini"),
    "connection.policy.openai": Message("draft.policy.openai"),
    "connection.policy.anthropic": Message("draft.policy.anthropic"),
    "connection.policy.openrouter": Message("draft.policy.openrouter"),
    "connection.policy.compatible": Message("draft.policy.compatible"),
}


@dataclass(frozen=True)
class ConsentTarget:
    """The connection a draft would be sent through now, with the data-policy note the consent states."""

    connection_id: int
    label: str
    policy: Message


class DraftUnavailable(Exception):
    """A step of the extraction failed in a way that a later retry may fix."""


class ExtractedClaims(BaseModel):
    """The fixed schema of a paid extraction reply."""

    claims: list[Annotated[str, Field(max_length=_MAX_CLAIM_CHARS)]] = Field(max_length=10)
    methods: list[Annotated[str, Field(max_length=_MAX_METHOD_CHARS)]] = Field(default_factory=list, max_length=5)


def save_upload(session: Session, data_dir: Path, filename: str, chunks: Iterable[bytes], *, now: datetime) -> Draft:
    """Store an uploaded PDF without consent; reject empty, oversized and non-PDF files."""
    directory = data_dir / "drafts"
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".upload-{secrets.token_hex(16)}"
    size, head = 0, b""
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as target:
            for chunk in chunks:
                if size < len(_MAGIC):
                    head = (head + chunk)[: len(_MAGIC)]
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise DraftInvalid(Message("draft.file_too_large"))
                target.write(chunk)
        if size == 0:
            raise DraftInvalid(Message("draft.file_empty"))
        if head != _MAGIC:
            raise DraftInvalid(Message("draft.file_not_pdf"))
        draft = Draft(
            filename=_display_name(filename),
            stored_path="",
            size_bytes=size,
            consent_at=None,
            status="stored",
            error=None,
            created_at=_iso(now),
        )
        session.add(draft)
        session.flush()
        final = directory / f"{draft.id}.pdf"
        os.replace(temporary, final)
        draft.stored_path = str(final)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return draft


def consent_target(session: Session) -> ConsentTarget | None:
    """The connection the reading role is bound to now; ``None`` before any connection is bound."""
    binding = session.get(RoleBinding, "reading")
    connection = session.get(AIConnection, binding.connection_id) if binding is not None else None
    if connection is None:
        return None
    preset = PRESETS.get(connection.preset)
    policy = _DATA_POLICY_NOTES.get(preset.data_policy_key, _GENERIC_POLICY) if preset is not None else _GENERIC_POLICY
    return ConsentTarget(connection.id, connection.label, policy)


def consent_given(session: Session, draft: Draft) -> bool:
    """Whether the Researcher agreed to send this draft through the connection the reading role is bound to now.

    Before any connection is bound, the draft's own consent time (the single-provider consent) is what counts.
    """
    target = consent_target(session)
    if target is None:
        return draft.consent_at is not None
    return session.get(DraftConsent, (draft.id, target.connection_id)) is not None


def give_consent(session: Session, draft_id: int, *, now: datetime) -> Draft:
    """Record consent to send one draft through the reading connection and queue its claim extraction.

    A draft waiting only because the role was rebound away and back is sent again without a new consent.
    """
    draft = _draft(session, draft_id)
    target = consent_target(session)
    if target is not None and not consent_given(session, draft):
        session.add(DraftConsent(draft_id=draft.id, connection_id=target.connection_id, consented_at=_iso(now)))
    if draft.consent_at is None:
        draft.consent_at = _iso(now)
    if draft.status == "stored":
        draft.status, draft.error = "queued", None
        action = open_action(session, "draft_extraction", "button", ("draft", draft.id), unit_count=1, now=now)
        with action_context(action.id):
            enqueue(session, "extract_draft", {"draft_id": draft.id}, idempotency_key=f"extract:{draft.id}", run_at=now)
    return draft


def extract_draft(session: Session, draft_id: int, *, llm: Any, job_id: int | None, now: datetime) -> None:
    """Propose claims and methods from a consented draft; an unreadable draft yields a reason instead.

    Raises ``DraftUnavailable`` when the model cannot be reached; the caller retries.
    """
    draft = session.get(Draft, draft_id)
    if draft is None or draft.status in {"unreadable", "done", "failed"}:
        return
    if not consent_given(session, draft):
        draft.status = "stored"
        return
    draft.status = "extracting"
    try:
        text = pdf_to_text(Path(draft.stored_path).read_bytes())
    except UnreadableDocument as error:
        draft.status, draft.error = "unreadable", error.reason
        return
    except OSError:
        draft.status, draft.error = "unreadable", "The stored file could not be read."
        return

    settings = session.get(Setting, 1)
    selection = model_for(session, "extract", draft_id=draft_id) if llm is None else None
    llm = selection.llm if selection is not None else llm
    model = selection.model if selection is not None else settings.model_extract if settings is not None else None
    if llm is None or model is None:
        raise DraftUnavailable("extraction model is not configured")
    try:
        result = paid_call(
            session,
            llm,
            stage="extract",
            model=model,
            job_id=job_id,
            system=DRAFT_EXTRACT_SYSTEM,
            user=extract_user(text),
            schema=ExtractedClaims,
            max_tokens=_MAX_TOKENS,
            connection_id=selection.connection.id if selection is not None else None,
            cost_class=(selection.connection.cost_class if selection is not None else None) or "priced",
            draft_id=draft_id,
            composition=[(CompositionKind.DRAFT_PART, 1, len(text))],
        )
    except (PriceUnknown, ProviderUnavailable) as error:
        raise DraftUnavailable("extraction model unavailable") from error
    except ModelOutputInvalid as invalid:
        result = invalid
    # paid_call committed the session, so the draft row must be loaded again before it is changed.
    draft = _draft(session, draft_id)
    if isinstance(result, BudgetReached):
        draft.status, draft.error = "failed", "Today's spending budget is reached; upload the draft again tomorrow."
        return
    if isinstance(result, ModelOutputInvalid):
        _LOG.warning("draft extraction reply rejected", extra={"draft": draft_id})
        draft.status, draft.error = "failed", "The model's reply could not be used."
        return
    known_methods = profile_methods(session)
    proposals = [("claim", text) for text in _proposal_texts(result.claims)]
    for text in _proposal_texts(result.methods):
        if text.casefold() not in known_methods:
            known_methods.add(text.casefold())
            proposals.append(("method", text))
    for kind, item in proposals:
        session.add(
            Proposal(
                import_id=None,
                draft_id=draft.id,
                arxiv_id=None,
                kind=kind,
                text=item,
                status="proposed",
                created_at=_iso(now),
            )
        )
    draft.status, draft.error = "done", None
    _LOG.info("draft proposals extracted", extra={"draft": draft_id, "proposal_count": len(proposals)})


def mark_extraction_failed(session: Session, draft_id: int) -> None:
    """Record that extraction gave up after its last attempt."""
    draft = session.get(Draft, draft_id)
    if draft is not None:
        draft.status, draft.error = "failed", "The model provider could not be reached."


def confirm_proposals(
    session: Session,
    draft_id: int,
    proposal_ids: list[int],
    *,
    disclosure_acknowledged: bool,
    methods_disclosure_acknowledged: bool = False,
    edited_methods: Mapping[int, str] | None = None,
) -> int:
    """Add the selected proposed claims and methods to the profile; the rest stay proposed.

    ``edited_methods`` maps a method proposal's id to the text the Researcher changed it to.
    """
    draft = _draft(session, draft_id)
    proposals = list(
        session.scalars(
            select(Proposal)
            .where(Proposal.draft_id == draft.id, Proposal.status == "proposed", Proposal.id.in_(proposal_ids))
            .order_by(Proposal.id)
        )
    )
    if not proposals:
        raise DraftInvalid(Message("draft.proposals_required"))
    edits = edited_methods or {}
    added = add_methods(
        session,
        [edits.get(proposal.id, proposal.text) for proposal in proposals if proposal.kind == "method"],
        disclosure_acknowledged=methods_disclosure_acknowledged,
    )
    for proposal in proposals:
        proposal.status = "confirmed"
        if proposal.kind == "method":
            continue
        added += 1
        add_claim(
            session,
            proposal.text,
            disclosure_acknowledged=disclosure_acknowledged,
            source="draft",
            source_ref=str(draft.id),
        )
    return added


def delete_draft(session: Session, draft_id: int) -> None:
    """Delete a draft, its proposals and its stored file."""
    draft = _draft(session, draft_id)
    session.execute(delete(Proposal).where(Proposal.draft_id == draft.id))
    Path(draft.stored_path).unlink(missing_ok=True)
    session.delete(draft)


def _draft(session: Session, draft_id: int) -> Draft:
    draft = session.get(Draft, draft_id)
    if draft is None:
        raise LookupError("draft not found")
    return draft


def _proposal_texts(values: list[str]) -> list[str]:
    seen: set[str] = set()
    texts: list[str] = []
    for value in values:
        text = " ".join(value.split())
        if text and text not in seen:
            seen.add(text)
            texts.append(text)
    return texts


def _display_name(filename: str) -> str:
    name = "".join(character for character in Path(filename.replace("\\", "/")).name if character.isprintable())
    return name.strip()[:200] or "draft.pdf"


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
