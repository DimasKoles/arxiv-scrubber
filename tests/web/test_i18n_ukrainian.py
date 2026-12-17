"""Ukrainian interface: pages render from the catalog with no English fallback (AC-01, AC-02, AC-03)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from babel.support import Translations
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.web import templating
from scripts.i18n import LOCALES
from tests.web.test_journal import PERIOD, _seed

# Messages that read the same in every language.
_NEUTRAL = frozenset(
    {
        "pdf",
        "%(amount)s USD",
        "arXiv:%(id)s",
        "arXiv:%(id)sv%(version)s",
        "arXiv: %(arxiv)s",
        "%(name)s · arxiv_scrubber",
        "English",
        "Українська",
        "Русский",
    }
)
_PAGES = [
    "/",
    "/profile",
    "/claims",
    "/imports/new",
    "/drafts",
    "/feedback",
    "/settings",
    "/schedule",
    "/status",
    "/journal",
]


@pytest.fixture(scope="module")
def ukrainian(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile the Ukrainian catalog next to the test, so it does not depend on a built .mo file."""
    target = tmp_path_factory.mktemp("locales") / "uk" / "LC_MESSAGES"
    target.mkdir(parents=True)
    with (LOCALES / "uk" / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale="uk")
    with (target / "messages.mo").open("wb") as output:
        write_mo(output, catalog)
    return target.parents[1]


class Recording(Translations):
    """The Ukrainian catalog that remembers each message answered with its English text."""

    fell_back: list[str]

    def _note(self, message: str, result: str) -> str:
        if result == message and message not in _NEUTRAL:
            self.fell_back.append(message)
        return result

    def gettext(self, message: str) -> str:
        return self._note(message, super().gettext(message))

    def ngettext(self, singular: str, plural: str, n: int) -> str:
        return self._note(singular if n == 1 else plural, super().ngettext(singular, plural, n))

    def pgettext(self, context: str, message: str) -> str:
        return self._note(message, super().pgettext(context, message))

    def npgettext(self, context: str, singular: str, plural: str, n: int) -> str:
        return self._note(singular if n == 1 else plural, super().npgettext(context, singular, plural, n))


@pytest.fixture
def recorded(ukrainian: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    with (ukrainian / "uk" / "LC_MESSAGES" / "messages.mo").open("rb") as source:
        translations = Recording(source)
    translations.fell_back = []
    monkeypatch.setattr(templating, "get_translations", lambda language: translations)
    yield translations.fell_back


@pytest.mark.parametrize("path", _PAGES)
def test_signed_in_pages_render_in_ukrainian_without_english_fallback(
    signed_in: TestClient, recorded: list[str], path: str
) -> None:
    page = signed_in.get(path, cookies={"lang": "uk"})

    assert page.status_code == 200
    assert 'lang="uk"' in page.text
    assert recorded == []


def test_signin_page_renders_in_ukrainian_for_a_visitor(account: TestClient, recorded: list[str]) -> None:
    page = account.get("/signin", headers={"Accept-Language": "uk-UA"})

    assert 'lang="uk"' in page.text
    assert "Увійти" in page.text
    assert recorded == []


def test_ukrainian_counts_use_three_plural_forms(ukrainian: Path) -> None:
    with (ukrainian / "uk" / "LC_MESSAGES" / "messages.mo").open("rb") as source:
        translations = Translations(source)
    one, many = "%(count)s paper.", "%(count)s papers."

    forms = {n: translations.ngettext(one, many, n) for n in (1, 2, 5, 11, 21, 22, 25)}

    assert forms[1] == forms[21] == "%(count)s стаття."
    assert forms[2] == forms[22] == "%(count)s статті."
    assert forms[5] == forms[11] == forms[25] == "%(count)s статей."


def test_a_text_without_translation_shows_english_not_an_identifier(ukrainian: Path) -> None:
    with (ukrainian / "uk" / "LC_MESSAGES" / "messages.mo").open("rb") as source:
        translations = Translations(source)

    assert (
        translations.gettext("A text added after the catalog was built") == "A text added after the catalog was built"
    )


def test_journal_page_and_export_render_in_ukrainian_with_one_amount_format(
    signed_in: TestClient, sessions: sessionmaker[Session], recorded: list[str]
) -> None:
    _seed(sessions)
    cookies = {"lang": "uk"}

    page = signed_in.get(f"/journal?{PERIOD}", cookies=cookies)
    export = signed_in.get(f"/journal/export?{PERIOD}", cookies=cookies)

    assert "0,0021 USD" in page.text and "0.0021" not in page.text
    assert "0,0021 USD" in export.text
    assert recorded == []
