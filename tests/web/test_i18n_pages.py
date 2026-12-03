"""Digest, paper, search, review and connection pages go through the catalog (AC-01, AC-06, AC-07)."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable

import pytest
from babel.support import Translations
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.web import templating

from .test_connections import _add, _provider, _use
from .test_digest import _announcement, _paper, _screening
from .test_paper import _seed_detail
from .test_review import _review_fixture
from .web_helpers import csrf_from

_TAG = re.compile(r"<script.*?</script>|<style.*?</style>|<[^>]+>", re.DOTALL)
_MARKED = re.compile(r"«.*?»", re.DOTALL)
_WORD = re.compile(r"[A-Za-z][A-Za-z_]+")
# Names that are not words of the interface language: the product name, the interface language codes and arXiv.
_NAMES = frozenset({"arxiv_scrubber", "arXiv", "en", "uk", "ru"})


def _mark(message: str) -> str:
    return f"«{message}»"


@pytest.fixture
def pseudo_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every language's catalog with one that wraps each looked-up message in « »."""

    class Pseudo(Translations):
        def gettext(self, message: str) -> str:
            return _mark(message)

        def ngettext(self, singular: str, plural: str, n: int) -> str:
            return _mark(singular if n == 1 else plural)

        def pgettext(self, context: str, message: str) -> str:
            return _mark(message)

        def npgettext(self, context: str, singular: str, plural: str, n: int) -> str:
            return _mark(singular if n == 1 else plural)

    monkeypatch.setattr(templating, "get_translations", lambda language: Pseudo())


def _unmarked_words(page: str, data: Iterable[str]) -> set[str]:
    """Words of the visible text that are neither looked up in the catalog nor the given data."""
    text = html.unescape(_TAG.sub("\n", page))
    for value in data:
        text = text.replace(value, "")
    return {word for word in _WORD.findall(_MARKED.sub("", text)) if word not in _NAMES}


def _digest(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        first = _announcement("2026-11-27")
        high, low = _paper(1), _paper(2)
        session.add_all((first, high, low))
        session.flush()
        session.add_all(
            (
                _screening(high.id, first.id, score=88, similarity=0.7, status="scored"),
                _screening(low.id, first.id, score=None, similarity=0.8, status="ranked"),
            )
        )


def test_digest_page_shows_every_text_through_the_catalog_and_paper_text_as_written(
    signed_in: TestClient, sessions: sessionmaker[Session], pseudo_catalog: None
) -> None:
    _digest(sessions)

    page = signed_in.get("/digest/2026-11-27").text

    assert "«Digest»" in page
    assert "Paper 1" in page and "«Paper 1»" not in page
    assert "Matches your research." in page and "«Matches your research.»" not in page
    assert _unmarked_words(page, ["Paper 1", "Paper 2", "Matches your research.", "Abstract"]) == set()


def test_digest_status_fragment_uses_the_request_language(
    signed_in: TestClient, sessions: sessionmaker[Session], pseudo_catalog: None
) -> None:
    with sessions.begin() as session:
        session.add(_announcement("2026-11-25", status="processing"))
        session.add(_announcement("2026-11-26", status="unavailable"))

    for day in ("2026-11-25", "2026-11-26", "2026-11-28"):
        fragment = signed_in.get(f"/digest/{day}", headers={"HX-Request": "true"})
        assert fragment.status_code == 200, day
        assert "«" in fragment.text, day
        assert _unmarked_words(fragment.text, []) == set(), day


def test_paper_page_translates_labels_and_keeps_paper_text_untranslated(
    signed_in: TestClient, sessions: sessionmaker[Session], pseudo_catalog: None
) -> None:
    paper_id, _ = _seed_detail(sessions, stale_reason="new_version")

    page = signed_in.get(f"/papers/{paper_id}").text

    data = [
        "A detailed paper",
        "A. Researcher, B. Scientist",
        "astro-ph.CO",
        "Directly tests your claim.",
        "we find no detectable signal below T = 2.1 K",
        "The effect vanishes below T.",
    ]
    assert "A detailed paper" in page and "we find no detectable signal below T = 2.1 K" in page
    assert _unmarked_words(page, data) == set()


def test_search_pages_are_marked(signed_in: TestClient, sessions: sessionmaker[Session], pseudo_catalog: None) -> None:
    form = signed_in.get("/search").text
    assert "«" in form
    assert _unmarked_words(form, []) == set()

    token = csrf_from(signed_in, "/search")
    rejected = signed_in.post("/search", data={"csrf_token": token, "period_start": "x", "period_end": "y"})
    assert rejected.status_code == 422
    assert "«Enter a date in YYYY-MM-DD format.»" in rejected.text


def test_review_pages_are_marked_and_keep_paper_text(
    signed_in: TestClient, sessions: sessionmaker[Session], pseudo_catalog: None
) -> None:
    start = signed_in.get("/review/start").text
    assert "«" in start
    assert _unmarked_words(start, []) == set()

    token = csrf_from(signed_in, "/review/start")
    rejected = signed_in.post("/review/start", data={"csrf_token": token, "period_start": "x", "period_end": "y"})
    assert "«Enter a date in YYYY-MM-DD format.»" in rejected.text

    review_id = _review_fixture(sessions)
    page = signed_in.get(f"/review/{review_id}").text
    assert "«" in page
    assert "Hidden paper" in page and "«Hidden paper»" not in page
    assert "The effect is real" in page and "«The effect is real»" not in page


@pytest.mark.parametrize("htmx", [False, True])
@pytest.mark.parametrize("preset", ["gemini", "openrouter", "openai", "anthropic", "openrouter_free", "compatible"])
def test_connection_instructions_are_marked_in_a_page_and_in_a_pop_up(
    signed_in: TestClient, pseudo_catalog: None, preset: str, htmx: bool
) -> None:
    headers = {"HX-Request": "true"} if htmx else {}

    page = signed_in.get(f"/connections/new/{preset}", headers=headers).text

    assert "«" in page
    assert _unmarked_words(page, ["docker", "compose"]) == set()


def test_connection_list_and_roles_pages_are_marked(signed_in: TestClient, pseudo_catalog: None) -> None:
    for path in ("/connections", "/connections/roles"):
        page = signed_in.get(path).text
        assert "«" in page, path
        assert _unmarked_words(page, []) == set(), path


def test_saved_connections_and_roles_form_are_marked_and_keep_the_researchers_label(
    signed_in: TestClient, pseudo_catalog: None
) -> None:
    _use(signed_in, _provider())
    assert _add(signed_in, label="My own key").status_code == 200

    for path in ("/connections", "/connections/roles"):
        page = signed_in.get(path).text
        assert "My own key" in page and "«My own key»" not in page, path
        assert _unmarked_words(page, ["My own key", "sk-", "claude-haiku", "anthropic"]) == set(), path
