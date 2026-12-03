"""Research-claim persistence and stale-verdict handling."""

from __future__ import annotations

from typing import cast

from sqlalchemy import update
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import Claim, Researcher, Verdict
from arxiv_scrubber.domain.errors import ClaimInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.services.profile import profile_changed

DISCLOSURE_MESSAGE = Message("claim.disclosure")


def add_claim(
    session: Session,
    text: str,
    *,
    disclosure_acknowledged: bool,
    source: str = "manual",
    source_ref: str | None = None,
) -> Claim:
    """Save a claim after the one-time provider disclosure."""
    text = _validated_text(text)
    researcher = _researcher(session)
    if researcher.claims_disclosure_ack_at is None:
        if not disclosure_acknowledged:
            raise ClaimInvalid(Message("claim.disclosure_confirm"))
        researcher.claims_disclosure_ack_at = utcnow_iso()
    now = utcnow_iso()
    claim = Claim(
        text=text,
        source=source,
        source_ref=source_ref,
        created_at=now,
        updated_at=now,
        deleted_at=None,
    )
    session.add(claim)
    profile_changed(session)
    return claim


def edit_claim(session: Session, claim_id: int, text: str) -> int:
    """Edit a live claim and mark verdicts which now need re-analysis."""
    claim = _live_claim(session, claim_id)
    text = _validated_text(text)
    if text == claim.text:
        return 0
    claim.text = text
    claim.updated_at = utcnow_iso()
    stale = _mark_verdicts_stale(session, claim_id)
    profile_changed(session)
    return stale


def delete_claim(session: Session, claim_id: int) -> int:
    """Soft-delete a live claim and mark verdicts which now need re-analysis."""
    claim = _live_claim(session, claim_id)
    claim.deleted_at = utcnow_iso()
    stale = _mark_verdicts_stale(session, claim_id)
    profile_changed(session)
    return stale


def _validated_text(text: str) -> str:
    text = text.strip()
    if not text:
        raise ClaimInvalid(Message("claim.required"))
    if len(text) > 1000:
        raise ClaimInvalid(Message("claim.length"))
    return text


def _researcher(session: Session) -> Researcher:
    researcher = session.get(Researcher, 1)
    if researcher is None:
        raise RuntimeError("researcher has not been created")
    return researcher


def _live_claim(session: Session, claim_id: int) -> Claim:
    claim = session.get(Claim, claim_id)
    if claim is None or claim.deleted_at is not None:
        raise LookupError("claim not found")
    return claim


def _mark_verdicts_stale(session: Session, claim_id: int) -> int:
    result = cast(
        CursorResult[object],
        session.execute(
            update(Verdict)
            .where(Verdict.claim_id == claim_id, Verdict.stale_reason.is_(None))
            .values(stale_reason="claim_changed")
        ),
    )
    return result.rowcount
