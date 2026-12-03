"""Catalog and template-source checks for the i18n foundation."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts.i18n import check_catalogs, untranslated_text_nodes

ROOT = Path(__file__).parents[1]
TEMPLATES = ROOT / "src" / "arxiv_scrubber" / "web" / "templates"

# T2 and T3 remove entries as they mark each template for extraction.
UNCONVERTED = frozenset(
    {
        "base.html",
    }
)


def test_catalogs_have_valid_syntax_without_fuzzy_or_bad_placeholders() -> None:
    assert check_catalogs() == []


def test_template_text_is_translatable_or_explicitly_deferred() -> None:
    unmarked = []
    for template in TEMPLATES.rglob("*.html"):
        relative = template.relative_to(TEMPLATES).as_posix()
        if relative in UNCONVERTED:
            continue
        if nodes := untranslated_text_nodes(template):
            unmarked.append(f"{relative}: {nodes}")
    assert unmarked == []


def test_template_lint_ignores_script_and_style_bodies(tmp_path: Path) -> None:
    template = tmp_path / "template.html"
    template.write_text(
        "<style>p { color: red }</style><script>const zone = 1;</script><p>Visible</p>", encoding="utf-8"
    )

    assert untranslated_text_nodes(template) == ["Visible"]


def test_template_lint_ignores_gettext_syntax_but_reports_visible_literals(tmp_path: Path) -> None:
    template = tmp_path / "template.html"
    template.write_text('<p>Visible</p>{{ _("Translated") }}{% trans %}Also translated{% endtrans %}', encoding="utf-8")

    assert untranslated_text_nodes(template) == ["Visible"]


def test_ukrainian_catalog_is_complete_with_three_plural_forms() -> None:
    from babel.messages.pofile import read_po

    from scripts.i18n import LOCALES

    with (LOCALES / "uk" / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale="uk")
    assert catalog.num_plurals == 3
    plural = [message for message in catalog if message.id and isinstance(message.id, tuple)]
    assert plural
    assert all(len(message.string) == 3 and all(message.string) for message in plural)
    assert [message.id for message in catalog if message.id and not all(message.string or [""])] == []


def test_russian_catalog_is_complete_with_three_plural_forms() -> None:
    from babel.messages.pofile import read_po

    from scripts.i18n import LOCALES

    with (LOCALES / "ru" / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale="ru")
    assert catalog.num_plurals == 3
    plural = [message for message in catalog if message.id and isinstance(message.id, tuple)]
    assert plural
    assert all(len(message.string) == 3 and all(message.string) for message in plural)
    assert [message.id for message in catalog if message.id and not all(message.string or [""])] == []


@pytest.mark.parametrize("language", ("uk", "ru"))
def test_strict_check_reports_an_untranslated_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str
) -> None:
    import scripts.i18n as i18n

    catalog = tmp_path / language / "LC_MESSAGES"
    catalog.mkdir(parents=True)
    (catalog / "messages.po").write_text('msgid ""\nmsgstr ""\n\nmsgid "Save"\nmsgstr ""\n', encoding="utf-8")
    monkeypatch.setattr(i18n, "LOCALES", tmp_path)

    assert any("untranslated entry 'Save'" in error for error in i18n.check_catalogs())


def test_terminology_table_covers_every_glossary_term_in_three_languages() -> None:
    glossary = (ROOT / "CONTEXT.md").read_text(encoding="utf-8").split("## Invariants")[0]
    terms = re.findall(r"^- ([^—]+?) — ", glossary, flags=re.MULTILINE)
    rows = {
        cells[0].lower(): cells
        for line in (ROOT / "docs" / "i18n" / "terminology.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("| ") and len(cells := [cell.strip() for cell in line.strip("|").split("|")]) == 3
    }
    assert terms
    missing = [term for term in terms if term.lower() not in rows]
    assert missing == []
    assert all(all(cells) for cells in rows.values())


def _write_catalogs(root: Path, source: list[str], translated: list[str]) -> Path:
    header = 'msgid ""\nmsgstr ""\n\n'
    pot = root / "messages.pot"
    pot.write_text(header + "".join(f'msgid "{text}"\nmsgstr ""\n\n' for text in source), encoding="utf-8")
    catalog = root / "uk" / "LC_MESSAGES"
    catalog.mkdir(parents=True)
    (catalog / "messages.po").write_text(
        header + "".join(f'msgid "{text}"\nmsgstr "T"\n\n' for text in translated), encoding="utf-8"
    )
    return pot


def test_check_reports_a_source_string_missing_from_the_ukrainian_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.i18n as i18n

    pot = _write_catalogs(tmp_path, ["Current", "New source text"], ["Current"])
    monkeypatch.setattr(i18n, "LOCALES", tmp_path)

    assert any("missing entry 'New source text'" in error for error in i18n.check_catalogs(pot))


def test_check_passes_when_the_ukrainian_catalog_has_every_source_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.i18n as i18n

    pot = _write_catalogs(tmp_path, ["Current"], ["Current"])
    monkeypatch.setattr(i18n, "LOCALES", tmp_path)

    assert i18n.check_catalogs(pot) == []


def test_check_reports_a_contextual_entry_missing_next_to_a_plain_entry_with_the_same_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.i18n as i18n

    header = 'msgid ""\nmsgstr ""\n\n'
    pot = tmp_path / "messages.pot"
    pot.write_text(
        header + 'msgid "queued"\nmsgstr ""\n\nmsgctxt "status"\nmsgid "queued"\nmsgstr ""\n', encoding="utf-8"
    )
    catalog = tmp_path / "uk" / "LC_MESSAGES"
    catalog.mkdir(parents=True)
    (catalog / "messages.po").write_text(header + 'msgid "queued"\nmsgstr "T"\n', encoding="utf-8")
    monkeypatch.setattr(i18n, "LOCALES", tmp_path)

    assert any("missing entry 'queued' (context 'status')" in error for error in i18n.check_catalogs(pot))
