"""Rules that keep fetched taxonomy entries safe."""

from __future__ import annotations

from arxiv_scrubber.domain.taxonomy import MAX_NAME_LENGTH, TaxonomyEntry, clean_entry


def test_clean_entry_accepts_an_official_entry() -> None:
    assert clean_entry("astro-ph.CO", "Cosmology and Nongalactic Astrophysics", "Astrophysics") == TaxonomyEntry(
        "astro-ph.CO", "Cosmology and Nongalactic Astrophysics", "Astrophysics"
    )


def test_clean_entry_rejects_codes_that_fail_the_profile_rule() -> None:
    for code in ("", "Category Name", "<script>", "cs.AI/../x", "a" * 41, "CS.AI"):
        assert clean_entry(code, "Name", "Group") is None


def test_clean_entry_collapses_whitespace_strips_control_characters_and_caps_lengths() -> None:
    entry = clean_entry("cs.AI", "  Artificial\x00  Intelligence\n" + "x" * 500, "G\troup")

    assert entry is not None
    assert entry.name.startswith("Artificial Intelligence x")
    assert len(entry.name) == MAX_NAME_LENGTH
    assert entry.group == "G roup"


def test_clean_entry_rejects_an_empty_name_or_group() -> None:
    assert clean_entry("cs.AI", "  ", "Group") is None
    assert clean_entry("cs.AI", "Name", "") is None
