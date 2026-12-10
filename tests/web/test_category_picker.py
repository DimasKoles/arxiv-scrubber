"""Category picker on the profile page: grouping, custom codes and sync with arXiv."""

from __future__ import annotations

import re
from html import unescape
from pathlib import Path

import pytest
from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from babel.support import Translations
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.arxiv.source import ArxivUnavailable
from arxiv_scrubber.adapters.store.models import ArxivCategory, ProfileCategory, ProfileMethodCategory, Setting
from arxiv_scrubber.web import templating
from scripts.i18n import LOCALES

from .web_helpers import csrf_from

FIXTURE = Path(__file__).parents[1] / "fixtures" / "arxiv" / "category_taxonomy.html"


def _checkbox(page: str, name: str, code: str) -> str:
    match = re.search(rf'<input type="checkbox" name="{re.escape(name)}" value="{re.escape(code)}"[^>]*>', page)
    assert match is not None, f"no {name} checkbox for {code}"
    return match.group(0)


def test_profile_shows_grouped_labelled_pickers_for_both_fields(signed_in: TestClient) -> None:
    page = signed_in.get("/profile").text

    assert "Cosmology and Nongalactic Astrophysics (astro-ph.CO)" in page
    assert page.count("<fieldset>") >= 2 * 20
    assert '<legend class="visually-hidden">Astrophysics</legend>' in page
    assert "data-picker-search" in page
    assert 'for="categories-search"' in page
    assert 'for="method_categories-search"' in page
    assert 'name="categories[]" value="cs.AI"' in page
    assert 'name="method_categories" value="cs.AI"' in page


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


@pytest.mark.usefixtures("compiled_catalogs")
def test_group_names_are_translated_and_category_names_stay_english(signed_in: TestClient) -> None:
    russian = signed_in.get("/profile", cookies={"lang": "ru"}).text
    ukrainian = signed_in.get("/profile", cookies={"lang": "uk"}).text

    for page, group in ((russian, "Астрофизика"), (ukrainian, "Астрофізика")):
        assert f'<legend class="visually-hidden">{group}</legend>' in page
        assert "Cosmology and Nongalactic Astrophysics (astro-ph.CO)" in page


def test_the_current_profile_is_checked_in_the_picker(signed_in: TestClient) -> None:
    page = signed_in.get("/profile").text

    assert "checked" in _checkbox(page, "categories[]", "astro-ph.CO")
    assert "checked" not in _checkbox(page, "categories[]", "astro-ph.IM")


def test_selecting_categories_in_the_picker_saves_as_before(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post(
        "/profile",
        data={"csrf_token": token, "categories[]": ["astro-ph.CO", "astro-ph.IM"], "method_categories": ["stat.ME"]},
    )

    assert response.status_code == 200
    with sessions() as session:
        assert session.scalars(select(ProfileCategory.category).order_by(ProfileCategory.category)).all() == [
            "astro-ph.CO",
            "astro-ph.IM",
        ]
        assert session.scalars(select(ProfileMethodCategory.category)).all() == ["stat.ME"]
    page = response.text
    assert "checked" in _checkbox(page, "categories[]", "astro-ph.IM")
    assert "checked" in _checkbox(page, "method_categories", "stat.ME")


def test_subscribed_categories_are_disabled_in_the_method_picker(signed_in: TestClient) -> None:
    page = signed_in.get("/profile").text

    assert " disabled" in _checkbox(page, "method_categories", "astro-ph.CO")
    assert " disabled" not in _checkbox(page, "method_categories", "astro-ph.IM")
    assert "Already a subscribed category" in page


def test_a_subscribed_category_posted_as_method_category_still_gets_the_server_error(signed_in: TestClient) -> None:
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post(
        "/profile", data={"csrf_token": token, "categories[]": ["astro-ph.CO"], "method_categories": ["astro-ph.CO"]}
    )

    assert response.status_code == 422
    assert 'id="method_categories-error"' in response.text


def test_no_category_selected_is_reported_next_to_the_picker(signed_in: TestClient) -> None:
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post("/profile", data={"csrf_token": token})

    assert response.status_code == 422
    assert 'id="categories-error"' in response.text


def test_custom_code_is_added_selected_saved_and_removed_again(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/profile")

    added = signed_in.post(
        "/profile/categories/custom",
        data={
            "csrf_token": token,
            "categories[]": ["astro-ph.CO"],
            "custom_code": "astro-ph.XY",
            "custom_name": "My area",
        },
    )

    assert added.status_code == 200
    assert "My area (astro-ph.XY)" in added.text
    assert "Other / custom" in added.text
    assert "checked" in _checkbox(added.text, "categories[]", "astro-ph.CO")  # unsaved form state survives

    signed_in.post("/profile", data={"csrf_token": token, "categories[]": ["astro-ph.CO", "astro-ph.XY"]})
    with sessions() as session:
        assert "astro-ph.XY" in session.scalars(select(ProfileCategory.category)).all()

    in_use = signed_in.post(
        "/profile/categories/custom/remove",
        data={"csrf_token": token, "categories[]": ["astro-ph.CO"], "remove_code": "astro-ph.XY"},
    )
    assert in_use.status_code == 422
    assert "is used by your profile" in in_use.text

    signed_in.post("/profile", data={"csrf_token": token, "categories[]": ["astro-ph.CO"]})
    removed = signed_in.post(
        "/profile/categories/custom/remove",
        data={"csrf_token": token, "categories[]": ["astro-ph.CO"], "remove_code": "astro-ph.XY"},
    )
    assert removed.status_code == 200
    assert "My area (astro-ph.XY)" not in removed.text
    with sessions() as session:
        assert session.get(ArxivCategory, "astro-ph.XY") is None


def test_invalid_custom_code_is_rejected_with_a_message(signed_in: TestClient) -> None:
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post(
        "/profile/categories/custom", data={"csrf_token": token, "custom_code": "Not A Code", "custom_name": "x"}
    )

    assert response.status_code == 422
    assert 'id="custom_code-error"' in response.text
    assert 'document.getElementById("custom_code").focus()' in response.text


def _fake_fetcher(signed_in: TestClient, text: str) -> None:
    signed_in.app.state.taxonomy_fetcher = lambda: text  # type: ignore[attr-defined]


def test_sync_preview_shows_the_diff_and_stores_nothing_until_confirmed(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    page = FIXTURE.read_text(encoding="utf-8").replace("(Methodology)", "(Methodology, renamed)")
    page = page.replace("cs.AR <span>", "cs.ZQ <span>")
    _fake_fetcher(signed_in, page)
    token = csrf_from(signed_in, "/profile")

    preview = signed_in.post("/profile/categories/sync", data={"csrf_token": token})

    assert preview.status_code == 200
    assert "Methodology, renamed" in preview.text
    assert "cs.ZQ" in preview.text
    assert "No longer listed by arXiv" in preview.text
    with sessions() as session:
        assert session.get(ArxivCategory, "cs.ZQ") is None
        assert session.get(Setting, 1).categories_synced_at is None  # type: ignore[union-attr]

    payload = re.search(r'name="payload" value="([^"]*)"', preview.text)
    assert payload is not None
    applied = signed_in.post(
        "/profile/categories/sync/apply", data={"csrf_token": token, "payload": unescape(payload.group(1))}
    )

    assert applied.status_code == 200
    assert "The category list was updated." in applied.text
    with sessions() as session:
        assert session.get(ArxivCategory, "cs.ZQ").source == "synced"  # type: ignore[union-attr]
        assert session.get(ArxivCategory, "cs.AR").listed == 0  # type: ignore[union-attr]
        assert session.get(Setting, 1).categories_synced_at is not None  # type: ignore[union-attr]
    profile = signed_in.get("/profile").text
    assert "Category list last updated from arXiv:" in profile
    assert "cs.ZQ" in profile
    assert "cs.AR" not in profile


def test_profile_category_that_arxiv_dropped_stays_and_is_marked(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    token = csrf_from(signed_in, "/profile")
    signed_in.post("/profile", data={"csrf_token": token, "categories[]": ["astro-ph.CO", "cs.AR"]})
    _fake_fetcher(signed_in, FIXTURE.read_text(encoding="utf-8").replace("cs.AR <span>", "cs.ZQ <span>"))
    preview = signed_in.post("/profile/categories/sync", data={"csrf_token": token})
    payload = re.search(r'name="payload" value="([^"]*)"', preview.text)
    assert payload is not None
    signed_in.post("/profile/categories/sync/apply", data={"csrf_token": token, "payload": unescape(payload.group(1))})

    profile = signed_in.get("/profile").text
    assert "checked" in _checkbox(profile, "categories[]", "cs.AR")
    assert "not listed by arXiv any more" in profile
    with sessions() as session:
        assert "cs.AR" in session.scalars(select(ProfileCategory.category)).all()


def test_sync_reports_an_unavailable_arxiv_without_changing_anything(signed_in: TestClient) -> None:
    def unavailable() -> str:
        raise ArxivUnavailable("down")

    signed_in.app.state.taxonomy_fetcher = unavailable  # type: ignore[attr-defined]
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post("/profile/categories/sync", data={"csrf_token": token})

    assert response.status_code == 502
    assert "could not be reached" in response.text


def test_sync_of_an_unchanged_list_says_so(signed_in: TestClient) -> None:
    _fake_fetcher(signed_in, FIXTURE.read_text(encoding="utf-8"))
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post("/profile/categories/sync", data={"csrf_token": token})

    assert "already up to date" in response.text
    assert 'action="/profile/categories/sync/apply"' not in response.text


HTMX = {"HX-Request": "true"}


def test_profile_sync_button_works_with_and_without_javascript(signed_in: TestClient) -> None:
    profile = signed_in.get("/profile").text

    assert 'formaction="/profile/categories/sync"' in profile  # the full-page flow without JavaScript
    assert 'hx-post="/profile/categories/sync"' in profile
    assert 'hx-disabled-elt="this"' in profile
    assert 'id="category-sync-progress"' in profile
    assert 'id="notices"' in profile


def test_htmx_sync_of_an_unchanged_list_answers_with_a_fading_notice_and_records_the_check(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _fake_fetcher(signed_in, FIXTURE.read_text(encoding="utf-8"))
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post("/profile/categories/sync", data={"csrf_token": token}, headers=HTMX)

    assert response.status_code == 200
    assert "<html" not in response.text
    assert "data-notice-autohide" in response.text
    assert 'role="status"' in response.text
    assert "The category list is up to date:" in response.text
    assert "matching arXiv" in response.text
    assert 'id="category-sync-status" hx-swap-oob="true"' in response.text
    assert "Category list last updated from arXiv:" in response.text
    assert "HX-Retarget" not in response.headers
    with sessions() as session:
        assert session.get(Setting, 1).categories_synced_at is not None  # type: ignore[union-attr]
        assert session.get(ArxivCategory, "cs.AR").listed == 1  # type: ignore[union-attr]


def test_htmx_sync_with_changes_answers_with_the_preview_and_stores_nothing(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    page = FIXTURE.read_text(encoding="utf-8").replace("cs.AR <span>", "cs.ZQ <span>")
    _fake_fetcher(signed_in, page)
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post("/profile/categories/sync", data={"csrf_token": token}, headers=HTMX)

    assert response.status_code == 200
    assert response.headers["HX-Retarget"] == "#category-sync-result"
    assert response.headers["HX-Reswap"] == "innerHTML"
    assert "cs.ZQ" in response.text
    assert "No longer listed by arXiv" in response.text
    assert 'action="/profile/categories/sync/apply"' in response.text
    assert "data-notice-autohide" not in response.text
    with sessions() as session:
        assert session.get(ArxivCategory, "cs.ZQ") is None
        assert session.get(Setting, 1).categories_synced_at is None  # type: ignore[union-attr]


def test_htmx_sync_with_an_unreachable_arxiv_answers_with_a_notice_that_stays(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    def unavailable() -> str:
        raise ArxivUnavailable("down")

    signed_in.app.state.taxonomy_fetcher = unavailable  # type: ignore[attr-defined]
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post("/profile/categories/sync", data={"csrf_token": token}, headers=HTMX)

    assert response.status_code == 200
    assert 'role="alert"' in response.text
    assert "could not be reached" in response.text
    assert "data-notice-autohide" not in response.text
    assert "hx-swap-oob" not in response.text
    with sessions() as session:
        assert session.get(Setting, 1).categories_synced_at is None  # type: ignore[union-attr]


def test_full_page_sync_of_an_unchanged_list_also_records_the_check(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _fake_fetcher(signed_in, FIXTURE.read_text(encoding="utf-8"))
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post("/profile/categories/sync", data={"csrf_token": token})

    assert "<html" in response.text
    with sessions() as session:
        assert session.get(Setting, 1).categories_synced_at is not None  # type: ignore[union-attr]


def test_applying_a_tampered_payload_is_refused(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    token = csrf_from(signed_in, "/profile")

    response = signed_in.post(
        "/profile/categories/sync/apply", data={"csrf_token": token, "payload": '[["cs.XX","x","y"]]'}
    )

    assert response.status_code == 400
    with sessions() as session:
        assert session.get(ArxivCategory, "cs.XX") is None


def test_sync_pages_need_a_signed_in_researcher(account: TestClient) -> None:
    assert account.post("/profile/categories/sync", data={}).status_code in (303, 403)
