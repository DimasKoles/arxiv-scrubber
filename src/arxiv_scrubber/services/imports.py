"""Import a researcher's own arXiv papers and confirm the topics and claims proposed from them."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.arxiv import ArxivSource, ArxivUnavailable, PaperMeta
from arxiv_scrubber.adapters.llm.client import ChatModel, ModelOutputInvalid, PriceUnknown, ProviderUnavailable
from arxiv_scrubber.adapters.llm.factory import model_for
from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import (
    Claim,
    Import,
    ImportItem,
    ProfileTopic,
    Proposal,
    Researcher,
    Setting,
)
from arxiv_scrubber.domain.arxiv_ids import parse_arxiv_id, split_ids
from arxiv_scrubber.domain.composition import CompositionKind
from arxiv_scrubber.domain.errors import ClaimInvalid, ImportInvalid, InvalidArxivId
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.services.actions import action_context, open_action
from arxiv_scrubber.services.budget import BudgetReached, paid_call
from arxiv_scrubber.services.profile import add_methods, profile_changed, profile_methods
from arxiv_scrubber.services.prompts import PAPER_EXTRACT_SYSTEM

_LOG = logging.getLogger("arxiv_scrubber")
_LOOKUP_ATTEMPTS = 3
_EXTRACT_MAX_TOKENS = 1000


class Extraction(BaseModel):
    """The fixed schema of a paid extraction reply."""

    topics: list[Annotated[str, StringConstraints(max_length=200)]] = Field(max_length=5)
    claims: list[Annotated[str, StringConstraints(max_length=500)]] = Field(max_length=5)
    methods: list[Annotated[str, StringConstraints(max_length=200)]] = Field(default_factory=list, max_length=5)


def start_import(session: Session, text: str, *, now: datetime) -> Import:
    """Validate the entered identifiers, then persist an import and enqueue its job."""
    ids = split_ids(text)
    if not ids:
        raise ImportInvalid(Message("import.identifiers_required"))
    malformed = []
    unique: dict[str, str] = {}
    for arxiv_id in ids:
        try:
            unique.setdefault(parse_arxiv_id(arxiv_id).id, arxiv_id)
        except InvalidArxivId:
            malformed.append(arxiv_id)
    if malformed:
        raise ImportInvalid(Message("import.identifiers_invalid", {"identifiers": ", ".join(malformed)}))
    ids = list(unique.values())
    timestamp = _iso(now)
    created = Import(status="queued", last_error=None, created_at=timestamp)
    session.add(created)
    session.flush()
    session.add_all(ImportItem(import_id=created.id, arxiv_id=arxiv_id, status="pending") for arxiv_id in ids)
    action = open_action(session, "import", "button", ("import", created.id), unit_count=len(ids), now=now)
    with action_context(action.id):
        enqueue(session, "import_papers", {"import_id": created.id}, idempotency_key=f"import:{created.id}", run_at=now)
    return created


def run_import(
    session: Session,
    import_id: int,
    *,
    source: ArxivSource,
    llm: ChatModel | None,
    now: datetime,
    job_id: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Look up the identifiers not yet handled and save model proposals for the papers found."""
    record = session.get(Import, import_id)
    if record is None:
        raise ValueError("import not found")
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("Settings have not been created.")
    record.status, record.last_error = "running", None
    items = list(
        session.scalars(
            select(ImportItem)
            .where(ImportItem.import_id == import_id, ImportItem.status.in_(("pending", "found")))
            .order_by(ImportItem.id)
        )
    )
    if items:
        try:
            papers = _lookup_with_retries(source, [item.arxiv_id for item in items], sleep)
        except ArxivUnavailable as error:
            record.status, record.last_error = "failed", str(error)
            return
        for item in items:
            item.status = "found" if papers.get(item.arxiv_id) is not None else "not_found"
        found = [(item, paper) for item in items if (paper := papers.get(item.arxiv_id)) is not None]
        selection = model_for(session, "extract") if llm is None else None
        llm = selection.llm if selection is not None else llm
        model = selection.model if selection is not None else settings.model_extract
        if found and (llm is None or not model):
            record.status, record.last_error = "failed", "No extraction model is configured in Settings."
            return
        if found and llm is not None and model:
            reason = _propose(
                session,
                record,
                found,
                llm,
                model,
                job_id,
                _iso(now),
                connection_id=selection.connection.id if selection is not None else None,
                cost_class=selection.connection.cost_class if selection is not None else "priced",
            )
            if reason is not None:
                record.status, record.last_error = "failed", reason
                return
    record.status = "ready"


def _lookup_with_retries(
    source: ArxivSource, ids: list[str], sleep: Callable[[float], None]
) -> dict[str, PaperMeta | None]:
    for attempt in range(_LOOKUP_ATTEMPTS):
        try:
            return source.lookup(ids)
        except ArxivUnavailable:
            if attempt == _LOOKUP_ATTEMPTS - 1:
                raise
            sleep(2**attempt)
    raise AssertionError("unreachable")


def _propose(
    session: Session,
    record: Import,
    found: list[tuple[ImportItem, PaperMeta]],
    llm: ChatModel,
    model: str,
    job_id: int | None,
    timestamp: str,
    *,
    connection_id: int | None = None,
    cost_class: str | None = None,
) -> str | None:
    """Save proposals paper by paper; return a failure reason, or ``None`` when the pass ended normally."""
    known_methods = profile_methods(session)
    for index, (item, paper) in enumerate(found):
        try:
            result = paid_call(
                session,
                llm,
                stage="extract",
                model=model,
                job_id=job_id,
                system=PAPER_EXTRACT_SYSTEM,
                user=f"Paper title: {paper.title}\nPaper abstract: {paper.abstract}",
                schema=Extraction,
                max_tokens=_EXTRACT_MAX_TOKENS,
                connection_id=connection_id,
                cost_class=cost_class or "priced",
                composition=[
                    (CompositionKind.TITLE, 1, len(paper.title)),
                    (CompositionKind.ABSTRACT, 1, len(paper.abstract)),
                ],
            )
        except PriceUnknown:
            return "The price of the extraction model is unknown."
        except ProviderUnavailable:
            return "The model provider is unavailable; please retry."
        except ModelOutputInvalid as invalid:
            result = invalid
        if isinstance(result, BudgetReached):
            for rest, _ in found[index:]:
                rest.status = "budget_reached"
            return None
        if isinstance(result, ModelOutputInvalid):
            _LOG.warning("extraction reply rejected", extra={"import": record.id})
            continue
        for kind, texts in (("topic", result.topics), ("claim", result.claims), ("method", result.methods)):
            for text in dict.fromkeys(value.strip() for value in texts if value.strip()):
                if kind == "method":
                    if text.casefold() in known_methods:
                        continue
                    known_methods.add(text.casefold())
                session.add(
                    Proposal(
                        import_id=record.id,
                        draft_id=None,
                        arxiv_id=item.arxiv_id,
                        kind=kind,
                        text=text,
                        status="proposed",
                        created_at=timestamp,
                    )
                )
        item.status = "done"
        session.flush()
    return None


def confirm_proposals(
    session: Session,
    import_id: int,
    proposal_ids: Sequence[int],
    *,
    disclosure_acknowledged: bool,
    methods_disclosure_acknowledged: bool = False,
    edited_methods: Mapping[int, str] | None = None,
) -> int:
    """Add the confirmed topics, claims and methods, reject the other open proposals, and return how many were added.

    ``edited_methods`` maps a method proposal's id to the text the Researcher changed it to.
    Raises ``ClaimInvalid`` or ``ProfileInvalid`` before changing anything when a disclosure is missing or a method is
    invalid.
    """
    record = session.get(Import, import_id)
    if record is None or record.status in ("queued", "running"):
        return 0
    proposals = list(
        session.scalars(
            select(Proposal).where(Proposal.import_id == import_id, Proposal.status == "proposed").order_by(Proposal.id)
        )
    )
    wanted = set(proposal_ids)
    chosen = [proposal for proposal in proposals if proposal.id in wanted]
    researcher = session.get(Researcher, 1)
    if researcher is None:
        raise RuntimeError("researcher has not been created")
    claims_need_ack = (
        any(proposal.kind == "claim" for proposal in chosen) and researcher.claims_disclosure_ack_at is None
    )
    if claims_need_ack and not disclosure_acknowledged:
        raise ClaimInvalid(Message("claim.disclosure_confirm"))
    edits = edited_methods or {}
    methods_added = add_methods(
        session,
        [edits.get(proposal.id, proposal.text) for proposal in chosen if proposal.kind == "method"],
        disclosure_acknowledged=methods_disclosure_acknowledged,
    )
    if claims_need_ack:
        researcher.claims_disclosure_ack_at = utcnow_iso()
    timestamp = utcnow_iso()
    known_topics = set(session.scalars(select(ProfileTopic.text).where(ProfileTopic.kind == "topic")))
    added = 0
    for proposal in proposals:
        if proposal not in chosen:
            proposal.status = "rejected"
            continue
        proposal.status = "confirmed"
        if proposal.kind == "method":
            continue
        if proposal.kind == "topic":
            if proposal.text in known_topics:
                continue
            known_topics.add(proposal.text)
            session.add(ProfileTopic(kind="topic", text=proposal.text, created_at=timestamp, updated_at=timestamp))
        else:
            session.add(
                Claim(
                    text=proposal.text,
                    source="own_paper",
                    source_ref=proposal.arxiv_id,
                    created_at=timestamp,
                    updated_at=timestamp,
                    deleted_at=None,
                )
            )
        added += 1
    if added:
        profile_changed(session)
    return added + methods_added


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
