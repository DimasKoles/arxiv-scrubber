"""The arXiv category catalogue: grouped listing, custom codes and sync with arXiv's taxonomy."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.db import utcnow_iso
from arxiv_scrubber.adapters.store.models import ArxivCategory, ProfileCategory, ProfileMethodCategory, Setting
from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.taxonomy import CUSTOM_GROUP, MAX_CODE_LENGTH, TaxonomyEntry, clean_entry


@dataclass(frozen=True)
class CategoryRow:
    code: str
    name: str
    group: str
    source: str
    listed: bool

    @property
    def removable(self) -> bool:
        return self.source == "custom"


@dataclass(frozen=True)
class TaxonomyDiff:
    added: list[TaxonomyEntry] = field(default_factory=list)
    changed: list[tuple[CategoryRow, TaxonomyEntry]] = field(default_factory=list)
    """Stored rows whose name or group differs from the fetched entry, or that are listed again."""
    unlisted: list[CategoryRow] = field(default_factory=list)
    """Stored rows arXiv no longer lists."""

    @property
    def empty(self) -> bool:
        return not (self.added or self.changed or self.unlisted)


def profile_codes(session: Session) -> set[str]:
    """Codes used by the profile, as subscribed or as method categories."""
    return set(session.scalars(select(ProfileCategory.category))) | set(
        session.scalars(select(ProfileMethodCategory.category))
    )


def list_categories(session: Session, selected: Iterable[str] = ()) -> list[CategoryRow]:
    """Rows for the picker: the catalogue without codes arXiv dropped and nobody uses, plus unknown selected codes."""
    wanted = set(selected) | profile_codes(session)
    categories = session.scalars(select(ArxivCategory).order_by(ArxivCategory.code))
    rows = [_row(category) for category in categories if category.listed or category.code in wanted]
    known = {category.code for category in session.scalars(select(ArxivCategory))}
    rows.extend(CategoryRow(code, code, CUSTOM_GROUP, "custom", True) for code in sorted(wanted - known))
    return rows


def add_custom_category(session: Session, code: str, name: str) -> None:
    """Add a custom code (or give a name to an existing custom one); catalogue codes are left alone."""
    entry = clean_entry(code, name.strip() or code.strip(), CUSTOM_GROUP)
    if entry is None or len(code.strip()) > MAX_CODE_LENGTH:
        raise ProfileInvalid(Message("category.custom_invalid"))
    existing = session.get(ArxivCategory, entry.code)
    if existing is None:
        session.add(
            ArxivCategory(
                code=entry.code,
                name=entry.name,
                group_name=CUSTOM_GROUP,
                source="custom",
                listed=1,
                updated_at=utcnow_iso(),
            )
        )
    elif existing.source != "custom":
        raise ProfileInvalid(Message("category.custom_exists", {"category": entry.code}))
    elif name.strip():
        existing.name = entry.name
        existing.updated_at = utcnow_iso()


def remove_custom_category(session: Session, code: str) -> None:
    """Delete a custom code that no profile entry uses."""
    category = session.get(ArxivCategory, code)
    if category is None or category.source != "custom":
        raise ProfileInvalid(Message("category.remove_not_custom", {"category": code}))
    if code in profile_codes(session):
        raise ProfileInvalid(Message("category.remove_in_use", {"category": code}))
    session.execute(delete(ArxivCategory).where(ArxivCategory.code == code))


def last_sync(session: Session) -> str | None:
    settings = session.get(Setting, 1)
    return settings.categories_synced_at if settings is not None else None


def plan_sync(session: Session, fetched: Sequence[TaxonomyEntry]) -> TaxonomyDiff:
    """Compare fetched entries with the catalogue without changing anything."""
    stored = {category.code: category for category in session.scalars(select(ArxivCategory))}
    incoming = {entry.code: entry for entry in fetched}
    added = [entry for code, entry in incoming.items() if code not in stored]
    changed = [
        (_row(stored[code]), entry)
        for code, entry in incoming.items()
        if code in stored
        and (
            stored[code].source == "custom"
            or (stored[code].name, stored[code].group_name) != (entry.name, entry.group)
            or not stored[code].listed
        )
    ]
    unlisted = [
        _row(category)
        for code, category in stored.items()
        if category.source != "custom" and category.listed and code not in incoming
    ]
    return TaxonomyDiff(added=added, changed=changed, unlisted=unlisted)


def apply_sync(session: Session, fetched: Sequence[TaxonomyEntry]) -> TaxonomyDiff:
    """Upsert fetched entries as synced, mark vanished ones unlisted (never delete) and record the time."""
    diff = plan_sync(session, fetched)
    now = utcnow_iso()
    for entry in diff.added:
        session.add(
            ArxivCategory(
                code=entry.code, name=entry.name, group_name=entry.group, source="synced", listed=1, updated_at=now
            )
        )
    for row, entry in diff.changed:
        category = session.get(ArxivCategory, row.code)
        assert category is not None  # noqa: S101 - planned from the same session
        category.name, category.group_name = entry.name, entry.group
        category.source, category.listed, category.updated_at = "synced", 1, now
    for row in diff.unlisted:
        category = session.get(ArxivCategory, row.code)
        assert category is not None  # noqa: S101 - planned from the same session
        category.listed, category.updated_at = 0, now
    settings = session.get(Setting, 1)
    if settings is not None:
        settings.categories_synced_at = now
    return diff


def _row(category: ArxivCategory) -> CategoryRow:
    return CategoryRow(category.code, category.name, category.group_name, category.source, bool(category.listed))
