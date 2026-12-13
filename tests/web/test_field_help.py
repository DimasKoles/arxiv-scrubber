"""Field-help controls and the consent labels on researcher-facing pages."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Claim
from arxiv_scrubber.web.templating import build_environment

from .web_helpers import add_working_connection

VOID = frozenset({"input", "br", "hr", "img", "meta", "link"})
BUTTON_TYPES = frozenset({"hidden", "submit", "button", "reset", "image"})
STAMP = "2026-11-27T00:00:00Z"


class _Node:
    def __init__(self, tag: str, attrs: dict[str, str | None]) -> None:
        self.tag = tag
        self.attrs = attrs
        self.has_help = False

    @property
    def classes(self) -> set[str]:
        return set((self.attrs.get("class") or "").split())


class _Coverage(HTMLParser):
    """Collect the controls of a page and the field-help buttons of the block that holds each control.

    A control belongs to its nearest ``div.field``; controls inside a category picker belong to the ``div.field`` that
    holds the whole picker, whose title carries the help.
    """

    def __init__(self) -> None:
        super().__init__()
        self._stack: list[_Node] = []
        self.controls: list[tuple[str, _Node | None]] = []
        self.help_keys: list[str] = []
        self.helps: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        node = _Node(tag, values)
        if tag == "details" and "data-field-help" in values:
            self.help_keys.append(values["data-field-help"] or "")
            for ancestor in self._stack:
                ancestor.has_help = True
        if tag == "summary" and "help-button" in (values.get("class") or ""):
            self.helps.append(values)
        if self._is_control(tag, values):
            self.controls.append((values.get("name") or values.get("id") or tag, self._container()))
        if tag not in VOID:
            self._stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        while self._stack and self._stack[-1].tag != tag:
            self._stack.pop()
        if self._stack:
            self._stack.pop()

    @staticmethod
    def _is_control(tag: str, attrs: dict[str, str | None]) -> bool:
        if tag in {"select", "textarea"}:
            return True
        return tag == "input" and (attrs.get("type") or "text") not in BUTTON_TYPES

    def _container(self) -> _Node | None:
        stack = self._stack
        pickers = [index for index, node in enumerate(stack) if "data-category-picker" in node.attrs]
        for node in reversed(stack[: pickers[0]] if pickers else stack):
            if node.tag == "div" and "field" in node.classes or "proposal-list" in node.classes:
                return node
        return None


def _missing_help(html: str) -> list[str]:
    if "<main" in html:  # the language switcher and the navigation belong to the layout, not to the page's fields
        html = html.split("<main", 1)[1].split("</main>", 1)[0]
    parser = _Coverage()
    parser.feed(html)
    missing = [name for name, container in parser.controls if container is None or not container.has_help]
    assert parser.controls, "the page has no controls: the test is not looking at a form"
    return missing


def _fragment(name: str, **context: Any) -> str:
    context.setdefault("csrf_token", "token")
    return build_environment().get_template(name).render(**context)


@pytest.fixture
def full_profile(signed_in: TestClient, sessions: sessionmaker[Session]) -> TestClient:
    add_working_connection(sessions)
    with sessions.begin() as session:
        session.add(
            Claim(
                text="The widget constant is seven.",
                source="manual",
                source_ref=None,
                created_at=STAMP,
                updated_at=STAMP,
            )
        )
    return signed_in


@pytest.mark.parametrize(
    "path",
    [
        "/profile",
        "/claims",
        "/connections/new/gemini",
        "/connections/new/compatible",
        "/connections/roles",
        "/review/start",
        "/schedule",
        "/imports/new",
        "/search",
        "/drafts",
    ],
)
def test_every_non_consent_input_of_a_page_has_a_help_button(full_profile: TestClient, path: str) -> None:
    page = full_profile.get(path)

    assert page.status_code == 200
    assert set(_missing_help(page.text)) <= {"disclosure_ack", "methods_disclosure_ack"}


def test_the_first_review_limit_has_help_with_and_without_the_free_key_advanced_block() -> None:
    review = SimpleNamespace(
        id=1, status="awaiting_confirmation", estimate_papers=3, estimate_low_micros=1, estimate_high_micros=2
    )
    context: dict[str, Any] = dict(
        review=review,
        running=False,
        calls=[],
        free_warnings=[],
        limit_pauses=[],
        queued=False,
        retrying_job=None,
        errors={},
        limit="",
    )
    paid = _fragment("review/estimate_status.html", free_limit=None, **context)
    free = _fragment("review/estimate_status.html", free_limit=1_000_000, **context)

    assert _missing_help(paid) == [] and 'data-field-help="review_limit"' in paid
    assert _missing_help(free) == [] and 'data-field-help="review_limit_free"' in free


def test_disclosure_checkboxes_use_the_consent_sentence_and_proposal_lists_have_help() -> None:
    draft = SimpleNamespace(id=1, status="proposed", error=None)
    proposals = [
        SimpleNamespace(id=1, kind="claim", text="A claim."),
        SimpleNamespace(id=2, kind="method", text="A method."),
    ]
    drafts = _fragment(
        "drafts_status.html",
        draft=draft, running=False, consent_needed=False, proposals=proposals, errors={}, edits={},
        disclosure_needed=True, disclosure_message="d", methods_disclosure_needed=True, methods_disclosure_message="m",
        target=None, provider=None,
    )  # fmt: skip
    record = SimpleNamespace(id=1, status="ready", last_error=None)
    item = SimpleNamespace(arxiv_id="2401.00001", status="found")
    imports = _fragment(
        "imports_status.html",
        record=record, running=False, flash=[], not_found=[], items=[item], proposals={"2401.00001": proposals},
        selected=set(), edits={}, disclosure_needed=True, disclosure_message="d", methods_disclosure_needed=True,
        methods_disclosure_message="m", progress_done=0,
    )  # fmt: skip

    for html in (drafts, imports):
        assert set(_missing_help(html)) <= {"disclosure_ack", "methods_disclosure_ack"}
        assert 'data-field-help="proposals"' in html
        assert 'data-field-help="claims_disclosure"' not in html
        assert 'data-field-help="methods_disclosure"' not in html
        assert 'for="disclosure_ack">I understand that claim texts' in html
        assert 'for="methods_disclosure_ack">I understand that methods' in html


def test_a_control_without_help_is_reported() -> None:
    html = (
        '<div class="field"><label for="a">A</label><input id="a" name="a"></div>'
        '<div class="field"><div class="field-heading"><label for="b">B</label>'
        '<details data-field-help="x"><summary class="help-button"></summary></details></div>'
        '<textarea id="b" name="b"></textarea></div>'
    )

    assert _missing_help(html) == ["a"]


def test_the_help_button_is_a_labelled_disclosure_with_the_four_parts() -> None:
    html = _fragment("components/form_field.html")  # macro-only template renders nothing by itself
    assert html.strip() == ""
    page = (
        build_environment()
        .from_string(
            '{% from "components/form_field.html" import form_field %}'
            '{{ form_field("topics", "Topics", help="topics") }}'
        )
        .render()
    )

    assert re.search(r'<details class="help-toggle" data-field-help="topics">', page)
    assert 'aria-expanded="false"' in page
    assert 'aria-label="What is this? Topics"' in page
    for part in ("What it is", "Why it is asked", "How it is used", "Example"):
        assert f"<dt>{part}</dt>" in page


def test_every_key_used_by_the_templates_has_a_text() -> None:
    environment = build_environment()
    source = "".join(
        environment.loader.get_source(environment, name)[0]  # type: ignore[union-attr]
        for name in environment.list_templates(extensions=["html"])
        if name != "components/field_help_texts.html"
    )
    used = set(re.findall(r'field_help\("([a-z_]+)"', source)) | set(re.findall(r'help="([a-z_]+)"', source))
    counters = environment.loader.get_source(environment, "components/counters.html")[0]  # type: ignore[union-attr]
    used = {key for key in used if not key.endswith("_")}  # "counter_" ~ key: one help per counter
    used |= {f"counter_{key}" for key in re.findall(r'^  "([a-z_]+)": _\(', counters, re.MULTILINE)}
    texts = environment.loader.get_source(environment, "components/field_help_texts.html")[0]  # type: ignore[union-attr]
    defined = set(re.findall(r'key == "([a-z_]+)"', texts))

    assert used and used <= defined
    for key in sorted(defined):
        assert environment.from_string(
            '{% from "components/field_help.html" import field_help %}{{ field_help(key) }}'
        ).render(key=key)
