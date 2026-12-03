"""Interest-profile persistence and embedding-job scheduling."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.jobs import enqueue
from arxiv_scrubber.adapters.store.models import (
    Claim,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Researcher,
    Setting,
)
from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.profile import validate_methods, validate_profile
from arxiv_scrubber.services.prompts import JUDGE_PROMPT_VERSION

METHODS_DISCLOSURE_MESSAGE = Message("profile.methods_disclosure")


def save_profile(
    session: Session,
    categories: Sequence[str],
    topics: Sequence[str],
    keywords: Sequence[str],
    methods: Sequence[str] = (),
    method_categories: Sequence[str] = (),
    *,
    methods_disclosure_acknowledged: bool = False,
) -> None:
    """Replace a researcher's profile and queue a fresh profile embedding."""
    validate_profile(categories, topics, keywords, methods, method_categories)
    _acknowledge_methods_disclosure(session, methods, methods_disclosure_acknowledged)
    now = utcnow_iso()
    session.execute(delete(ProfileCategory))
    session.execute(delete(ProfileMethodCategory))
    session.execute(delete(ProfileTopic))
    session.add_all(ProfileCategory(category=category, created_at=now) for category in categories)
    session.add_all(ProfileMethodCategory(category=category, created_at=now) for category in method_categories)
    session.add_all(
        ProfileTopic(
            kind=kind,
            text=text.strip() if kind == "method" else text,
            created_at=now,
            updated_at=now,
        )
        for kind, values in (("topic", topics), ("keyword", keywords), ("method", methods))
        for text in values
    )
    profile_changed(session)


def profile_methods(session: Session) -> set[str]:
    """Return the case-folded methods already in the profile."""
    return {text.casefold() for text in session.scalars(select(ProfileTopic.text).where(ProfileTopic.kind == "method"))}


def add_methods(session: Session, methods: Sequence[str], *, disclosure_acknowledged: bool) -> int:
    """Add methods that are not yet in the profile and return how many were added.

    Raises ``ProfileInvalid`` for an invalid method or a missing one-time disclosure, before changing anything.
    """
    known = profile_methods(session)
    fresh: dict[str, str] = {}
    for method in methods:
        text = method.strip()
        if text.casefold() not in known:
            fresh.setdefault(text.casefold(), text)
    validate_methods(list(fresh.values()))
    if not fresh:
        return 0
    _acknowledge_methods_disclosure(session, list(fresh), disclosure_acknowledged)
    now = utcnow_iso()
    session.add_all(ProfileTopic(kind="method", text=text, created_at=now, updated_at=now) for text in fresh.values())
    profile_changed(session)
    return len(fresh)


def fingerprint(session: Session) -> str:
    """Return the stable fingerprint used to reuse profile-dependent judgements."""
    profile: dict[str, list[str] | int] = {}
    for kind in ("topic", "keyword", "method"):
        values = session.scalars(select(ProfileTopic.text).where(ProfileTopic.kind == kind))
        profile[kind] = sorted(_normalise(text) for text in values)
    profile["claims"] = sorted(
        _normalise(text) for text in session.scalars(select(Claim.text).where(Claim.deleted_at.is_(None)))
    )
    profile["judge_prompt"] = JUDGE_PROMPT_VERSION
    encoded = json.dumps(profile, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def profile_changed(session: Session) -> int:
    """Increment the revision and queue the embedding that represents it."""
    settings = session.get(Setting, 1)
    if settings is None:
        raise RuntimeError("settings have not been created")
    settings.profile_revision += 1
    revision = settings.profile_revision
    enqueue(
        session,
        "embed_profile",
        {"profile_revision": revision},
        idempotency_key=f"embed_profile:{revision}",
    )
    return revision


def _acknowledge_methods_disclosure(session: Session, methods: Sequence[str], acknowledged: bool) -> None:
    if not methods:
        return
    researcher = session.get(Researcher, 1)
    if researcher is None:
        raise RuntimeError("researcher has not been created")
    if researcher.methods_disclosure_ack_at is None:
        if not acknowledged:
            raise ProfileInvalid(Message("profile.methods_disclosure_confirm"))
        researcher.methods_disclosure_ack_at = utcnow_iso()


def _normalise(value: str) -> str:
    return " ".join(value.split())
