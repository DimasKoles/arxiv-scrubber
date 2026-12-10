"""The category catalogue: seeding, custom codes and sync with a recorded taxonomy."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv.taxonomy import parse_taxonomy_page
from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import ArxivCategory, ProfileCategory, ProfileMethodCategory, Setting
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.domain.taxonomy import TaxonomyEntry
from arxiv_scrubber.services.categories import (
    add_custom_category,
    apply_sync,
    last_sync,
    list_categories,
    plan_sync,
    remove_custom_category,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "arxiv" / "category_taxonomy.html"


@pytest.fixture
def session(tmp_path: Path) -> Session:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions: sessionmaker[Session] = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=1,
                top_n=1,
                analysis_threshold=1,
                embedding_model="embed",
                profile_revision=0,
                updated_at="now",
            )
        )
        session.commit()
        return session


def _recorded() -> list[TaxonomyEntry]:
    return parse_taxonomy_page(FIXTURE.read_text(encoding="utf-8"))


def test_migration_seeds_the_bundled_snapshot(session: Session) -> None:
    rows = list_categories(session)

    assert len(rows) == 155
    assert {row.source for row in rows} == {"bundled"}
    assert last_sync(session) is None


def test_custom_code_is_added_listed_and_removed_when_unused(session: Session) -> None:
    add_custom_category(session, "astro-ph.XY", "My extension")
    session.commit()

    row = next(row for row in list_categories(session) if row.code == "astro-ph.XY")
    assert (row.name, row.group, row.source, row.removable) == ("My extension", "Other / custom", "custom", True)

    remove_custom_category(session, "astro-ph.XY")
    session.commit()
    assert all(row.code != "astro-ph.XY" for row in list_categories(session))


def test_custom_code_without_a_name_is_shown_by_its_code(session: Session) -> None:
    add_custom_category(session, "foo-bar", "")

    assert session.get(ArxivCategory, "foo-bar").name == "foo-bar"  # type: ignore[union-attr]


@pytest.mark.parametrize("code", ["", "not a code", "UPPER.xy", "a" * 50])
def test_custom_code_must_follow_the_profile_code_rule(session: Session, code: str) -> None:
    with pytest.raises(ProfileInvalid) as error:
        add_custom_category(session, code, "")

    assert error.value.message.code == "category.custom_invalid"


def test_custom_code_cannot_replace_an_arxiv_category(session: Session) -> None:
    with pytest.raises(ProfileInvalid) as error:
        add_custom_category(session, "astro-ph.CO", "Mine")

    assert error.value.message.code == "category.custom_exists"


def test_custom_code_used_by_the_profile_cannot_be_removed(session: Session) -> None:
    add_custom_category(session, "foo-bar", "")
    session.add(ProfileMethodCategory(category="foo-bar", created_at="now"))
    session.commit()

    with pytest.raises(ProfileInvalid) as error:
        remove_custom_category(session, "foo-bar")

    assert error.value.message.code == "category.remove_in_use"


def test_only_custom_codes_can_be_removed(session: Session) -> None:
    with pytest.raises(ProfileInvalid) as error:
        remove_custom_category(session, "astro-ph.CO")

    assert error.value.message.code == "category.remove_not_custom"


def test_sync_with_the_unchanged_taxonomy_has_nothing_to_apply(session: Session) -> None:
    assert plan_sync(session, _recorded()).empty


def test_sync_previews_then_applies_additions_renames_and_removals(session: Session) -> None:
    fetched = [entry for entry in _recorded() if entry.code != "cs.AR"]
    fetched = [
        TaxonomyEntry(entry.code, "Cosmology, renamed", entry.group) if entry.code == "astro-ph.CO" else entry
        for entry in fetched
    ]
    fetched.append(TaxonomyEntry("cs.ZZ", "Brand New", "Computer Science"))

    diff = plan_sync(session, fetched)

    assert [entry.code for entry in diff.added] == ["cs.ZZ"]
    assert [(row.name, entry.name) for row, entry in diff.changed] == [
        ("Cosmology and Nongalactic Astrophysics", "Cosmology, renamed")
    ]
    assert [row.code for row in diff.unlisted] == ["cs.AR"]
    assert session.get(ArxivCategory, "cs.ZZ") is None  # a plan stores nothing

    apply_sync(session, fetched)
    session.commit()

    assert session.get(ArxivCategory, "cs.ZZ").source == "synced"  # type: ignore[union-attr]
    assert session.get(ArxivCategory, "astro-ph.CO").name == "Cosmology, renamed"  # type: ignore[union-attr]
    assert session.get(ArxivCategory, "cs.AR").listed == 0  # type: ignore[union-attr]
    assert last_sync(session) is not None
    assert plan_sync(session, fetched).empty


def test_a_dropped_category_used_by_the_profile_stays_selectable_and_marked(session: Session) -> None:
    session.add(ProfileCategory(category="cs.AR", created_at="now"))
    session.commit()

    apply_sync(session, [entry for entry in _recorded() if entry.code != "cs.AR"])
    session.commit()

    rows = {row.code: row for row in list_categories(session)}
    assert rows["cs.AR"].listed is False
    assert session.query(ProfileCategory).count() == 1


def test_a_dropped_category_nobody_uses_leaves_the_picker(session: Session) -> None:
    apply_sync(session, [entry for entry in _recorded() if entry.code != "cs.AR"])
    session.commit()

    assert "cs.AR" not in {row.code for row in list_categories(session)}
    assert session.get(ArxivCategory, "cs.AR") is not None


def test_a_custom_code_that_arxiv_starts_listing_becomes_a_synced_category(session: Session) -> None:
    add_custom_category(session, "cs.ZZ", "Mine")
    fetched = [*_recorded(), TaxonomyEntry("cs.ZZ", "Official", "Computer Science")]

    apply_sync(session, fetched)
    session.commit()

    category = session.get(ArxivCategory, "cs.ZZ")
    assert category is not None
    assert (category.name, category.source) == ("Official", "synced")


def test_unknown_profile_codes_are_listed_in_the_custom_group(session: Session) -> None:
    rows = list_categories(session, selected=["made-up"])

    assert next(row for row in rows if row.code == "made-up").group == "Other / custom"
