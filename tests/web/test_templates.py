"""The shared layout and component macros render and escape untrusted text."""

from __future__ import annotations

import io
import re
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
from babel.support import Translations

from arxiv_scrubber.i18n import get_translations
from arxiv_scrubber.web.templating import WEB_DIR, build_environment
from scripts.i18n import LOCALES

PAYLOAD = "<script>alert(1)</script>"


def _render(source: str, **context: object) -> str:
    return build_environment().from_string(source).render(**context)


def test_every_component_macro_exists_and_escapes_untrusted_text() -> None:
    entry = SimpleNamespace(
        paper_id=3, arxiv_id="2611.01234", title=PAYLOAD, reason=PAYLOAD, score=None, shown_score=42, status=PAYLOAD,
        screening_id=9, mark="relevant", topic_score=None, method_score=None,
        revised_version=None, first_submitted=None,
    )  # fmt: skip
    verdict = SimpleNamespace(
        id=4,
        claim_text=PAYLOAD,
        label=PAYLOAD,
        quote=PAYLOAD,
        explanation=PAYLOAD,
        paper_version=2,
        claim_number=1,
        stale_reason=PAYLOAD,
        mark=None,
        model=PAYLOAD,
        made_at=PAYLOAD,
    )
    html = _render(
        """
        {% from "components/banner.html" import banner %}
        {% from "components/form_field.html" import form_field %}
        {% from "components/paper_entry.html" import paper_entry %}
        {% from "components/status_badge.html" import status_badge %}
        {% from "components/verdict_card.html" import verdict_card %}
        {% from "components/feedback_buttons.html" import feedback_buttons %}
        {% from "components/proposal_list.html" import proposal_list %}
        {% from "components/polling_fragment.html" import polling_fragment %}
        {% from "components/empty_state.html" import empty_state %}
        {% from "components/layout.html" import top_nav %}
        {{ banner("error", payload) }}{{ form_field("name", payload, payload, payload) }}
        {{ paper_entry(entry, "tok") }}{{ status_badge(payload) }}{{ verdict_card(verdict, "tok") }}
        {{ feedback_buttons("x", "/x/1", (("a", payload),), "a", "tok", payload) }}
        {{ proposal_list([proposal], "/confirm", "tok") }}
        {% call polling_fragment("job", "/job", true) %}{{ payload }}{% endcall %}
        {{ empty_state(payload, payload, "/go") }}{{ top_nav("tok") }}
        """,
        payload=PAYLOAD,
        entry=entry,
        verdict=verdict,
        proposal=SimpleNamespace(id=1, text=PAYLOAD),
    )

    assert PAYLOAD not in html
    assert "&lt;script&gt;" in html
    assert "42/100" in html
    assert "ranked only" in html
    assert 'hx-trigger="every 3s"' in html
    assert 'name="proposal_ids[]"' in html
    assert 'href="/papers/3"' in html


def _nav(language: str = "en", next_path: str = "/search") -> str:
    environment = build_environment()
    translations = get_translations(language)
    cast(Any, environment).install_gettext_callables(
        translations.gettext, translations.ngettext, newstyle=True, pgettext=translations.pgettext
    )
    template = environment.from_string(
        '{% from "components/layout.html" import top_nav %}{{ top_nav("tok", lang, next_path=next_path) }}'
    )
    return template.render(lang=language, next_path=next_path)


def test_top_nav_has_a_home_link_and_marks_the_current_page_without_colour_alone() -> None:
    html = _nav(next_path="/search")

    assert '<a class="nav-brand" href="/">arxiv_scrubber</a>' in html
    assert 'href="/search" aria-current="page"' in html
    assert html.count("aria-current") == 1
    assert 'type="checkbox"' in html
    assert '[aria-current="page"]' in (WEB_DIR / "static" / "app.css").read_text(encoding="utf-8")


def test_feedback_selected_state_uses_a_filled_button_and_checkmark() -> None:
    css = (WEB_DIR / "static" / "app.css").read_text(encoding="utf-8")

    assert ".feedback-choice.is-selected" in css
    assert "background: var(--color-primary)" in css
    assert "color: var(--color-on-primary)" in css


def test_top_nav_has_an_accessible_menu_button_for_the_scripted_mobile_menu() -> None:
    html = _nav()

    assert (
        '<button class="nav-menu-button" type="button" aria-expanded="false" aria-controls="primary-navigation">'
        in html
    )


@pytest.mark.parametrize("language", ["en", "uk", "ru"])
def test_top_nav_groups_links_and_no_two_links_share_a_label(language: str) -> None:
    html = _nav(language)

    labels = re.findall(r"<a href=\"/[^\"]*\"[^>]*>([^<]+)</a>", html)
    assert len(labels) == 16
    assert len(set(labels)) == 16
    assert html.count("<summary>") == 2
    assert 'class="nav-heading"' in html
    assert html.index('href="/digest"') < html.index("<summary>") < html.index('href="/profile"')
    assert html.index('href="/profile"') < html.rindex("<summary>") < html.index('href="/connections"')


def _compiled(language: str) -> Translations:
    """Compile a checked-in catalog, so the test does not depend on a built .mo file (CI builds none)."""
    with (LOCALES / language / "LC_MESSAGES" / "messages.po").open(encoding="utf-8") as source:
        catalog = read_po(source, locale=language)
    buffer = io.BytesIO()
    write_mo(buffer, catalog)
    buffer.seek(0)
    return Translations(buffer)


@pytest.mark.parametrize(
    ("language", "group_label", "feedback_label"),
    [
        ("en", "Below profile threshold (2)", "Not relevant"),
        ("ru", "Ниже порога профиля (2)", "Не релевантно"),
        ("uk", "Нижче порогу профілю (2)", "Нерелевантно"),
    ],
)
def test_digest_below_threshold_group_label_differs_from_feedback(
    language: str, group_label: str, feedback_label: str
) -> None:
    translations = _compiled(language)

    group = translations.gettext("Below profile threshold (%(count)s)") % {"count": 2}
    feedback = translations.gettext("Not relevant")

    assert group == group_label
    assert feedback == feedback_label
    assert group != feedback


@pytest.mark.parametrize(
    ("language", "counts", "expected"),
    [
        (
            "ru",
            (1, 3, 25),
            (
                "Рассмотрена 1 сохранённая статья.",
                "Рассмотрены 3 сохранённые статьи.",
                "Рассмотрено 25 сохранённых статей.",
            ),
        ),
        (
            "uk",
            (1, 3, 25),
            ("Розглянуто 1 збережену статтю.", "Розглянуто 3 збережені статті.", "Розглянуто 25 збережених статей."),
        ),
    ],
)
def test_considered_papers_uses_each_russian_and_ukrainian_plural_form(
    language: str, counts: tuple[int, int, int], expected: tuple[str, str, str]
) -> None:
    translations = _compiled(language)

    rendered = tuple(
        translations.ngettext(
            "%(count)s stored paper was considered.", "%(count)s stored papers were considered.", count
        )
        % {"count": count}
        for count in counts
    )

    assert rendered == expected


def test_top_nav_initial_review_label_is_not_the_overview_label(monkeypatch: pytest.MonkeyPatch) -> None:
    compiled = {language: _compiled(language) for language in ("ru", "uk")}
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "get_translations", lambda language: compiled.get(language, Translations()))

    assert ">Initial review</a>" in _nav("en")
    assert ">Початковий огляд</a>" in _nav("uk")
    assert ">Первичный обзор</a>" in _nav("ru")


def test_language_switcher_keeps_its_submit_button_only_as_the_no_script_fallback() -> None:
    html = _nav()

    assert "<noscript><button" in html
    assert 'onchange="this.form.submit()"' in html


def test_polling_fragment_stops_polling_when_the_job_is_finished() -> None:
    html = _render(
        '{% from "components/polling_fragment.html" import polling_fragment %}'
        '{% call polling_fragment("job", "/job", false) %}done{% endcall %}'
    )
    assert "hx-trigger" not in html
    assert "done" in html
