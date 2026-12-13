"""One term per concept in the interface and plain-word labels for search, feedback and roles."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from babel.support import Translations
from fastapi.testclient import TestClient

from arxiv_scrubber.web import templating
from scripts.i18n import LOCALES

# Variants the glossary in CONTEXT.md retired, per language.
_RETIRED = {
    "ru": re.compile(r"научн\w* утвержден|начальн\w* обзор|первонач\w* обзор|первый обзор|первого обзора", re.I),
    "uk": re.compile(r"наукове твердження|наукових тверджен|первинн\w* огляд|перший огляд|першого огляду", re.I),
}


def _texts(language: str) -> list[str]:
    with (LOCALES / language / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale=language)
    texts: list[str] = []
    for message in catalog:
        if message.id:
            texts.extend(text for text in (message.string if isinstance(message.string, tuple) else (message.string,)))
    return texts


@pytest.mark.parametrize("language", ["ru", "uk"])
def test_catalogs_use_one_term_per_concept(language: str) -> None:
    offenders = [text for text in _texts(language) if _RETIRED[language].search(text)]

    assert offenders == []


@pytest.mark.parametrize(("language", "term"), [("ru", "первичный обзор"), ("uk", "початковий огляд")])
def test_the_initial_review_has_its_canonical_name(language: str, term: str) -> None:
    assert any(term in text.lower() for text in _texts(language))


@pytest.mark.parametrize("language", ["ru", "uk"])
def test_a_paused_digest_does_not_decline_the_weekday(language: str) -> None:
    with (LOCALES / language / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale=language)
    pause = next(message for message in catalog if str(message.id).startswith("Paused: %(reason)s"))

    assert re.search(r"\b[воу] %\(when\)s", str(pause.string)) is None
    assert "%(when)s" in str(pause.string)


@pytest.fixture
def compiled_catalogs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile the ru and uk catalogs from their .po files, so the test does not depend on a built .mo file."""
    loaded: dict[str, Translations] = {}
    for language in ("ru", "uk"):
        with (LOCALES / language / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
            catalog = read_po(source, locale=language)
        target = tmp_path / language / "LC_MESSAGES"
        target.mkdir(parents=True)
        with (target / "messages.mo").open("wb") as output:
            write_mo(output, catalog)
        with (target / "messages.mo").open("rb") as compiled:
            loaded[language] = Translations(compiled)
    monkeypatch.setattr(templating, "get_translations", lambda language: loaded.get(language, Translations()))


def test_the_menu_names_what_the_pages_do(signed_in: TestClient) -> None:
    page = signed_in.get("/search").text

    assert ">Papers by period</a>" in page
    assert ">Ranking quality</a>" in page
    assert "<h1>Papers by period</h1>" in page
    assert "There is no text query." in page


@pytest.mark.usefixtures("compiled_catalogs")
@pytest.mark.parametrize(
    ("language", "search", "feedback"),
    [("ru", "Статьи за период", "Качество подборки"), ("uk", "Статті за період", "Якість добірки")],
)
def test_the_glossary_names_reach_the_menu_and_the_pages(
    signed_in: TestClient, language: str, search: str, feedback: str
) -> None:
    search_page = signed_in.get("/search", cookies={"lang": language}).text
    feedback_page = signed_in.get("/feedback", cookies={"lang": language}).text

    assert f">{search}</a>" in search_page
    assert f"<h1>{search}</h1>" in search_page
    assert f">{feedback}</a>" in feedback_page
    assert f"<h1>{feedback}</h1>" in feedback_page


def test_the_feedback_page_explains_each_figure_and_a_good_value(signed_in: TestClient) -> None:
    page = signed_in.get("/feedback").text

    assert "<h1>Ranking quality</h1>" in page
    assert "A good value is 70% or more." in page
    assert "A good value is 80% or more." in page
    assert "Fewer is better." in page


def test_the_consent_checkboxes_say_what_the_researcher_agrees_to(signed_in: TestClient) -> None:
    claims = signed_in.get("/claims").text
    profile = signed_in.get("/profile").text

    assert ">I understand that claim texts are sent to the external language-model provider" in claims
    assert ">I understand that methods are sent to the language-model provider" in profile


@pytest.mark.parametrize(
    ("role", "name"),
    [("reading", "paper reading"), ("judging", "paper judging"), ("judging_analysis", "analysis decision")],
)
def test_a_role_shows_its_name_not_its_stored_id(role: str, name: str) -> None:
    labels = templating.templates.env.get_template("status_labels.html").module

    assert str(labels.role_label(role)) == name  # type: ignore[attr-defined]
