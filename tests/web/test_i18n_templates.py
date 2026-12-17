"""Group A pages go through the catalog: a prefixing catalog must leave no visible English (AC-01, AC-03, AC-07)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from babel.support import Translations
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Announcement, Claim, Job
from arxiv_scrubber.web import templating
from arxiv_scrubber.web.templating import build_environment

from .web_helpers import csrf_from

MARK = "«"
# Researcher data and fixtures that are rendered as data, never translated (AC-06).
# Service and domain texts stay English until T4 converts them to message codes.
DEFERRED = (
    "At least one arXiv category is needed because the digest only covers subscribed categories.",
    "Claim texts are sent to the external language-model provider during deep analysis.",
)
DATA = (
    "researcher",
    "api.example.test",
    "astro-ph.CO",
    "cs.AI",
    "draft-v3.pdf",
    "The widget constant is seven.",
    "2401.00001",
    "2611.00001",
    "boom: upstream said no",
    "2026-11-27T22:00:00Z",
    "Fri, 27 November",
    "in 1 hr 12 min",  # locale-formatted duration (Babel), not a catalog message
)


# Official arXiv category names are shown in English in every language (owner decision).
CATEGORY_LABELS = tuple(
    f"{entry['name']} ({entry['code']})"
    for entry in json.loads(
        (Path(__file__).parents[2] / "src" / "arxiv_scrubber" / "data" / "arxiv_taxonomy.json").read_text("utf-8")
    )
)


class PrefixedTranslations(Translations):
    """A catalog that wraps every message, so untranslated literals stand out."""

    def gettext(self, message: str) -> str:
        return f"{MARK}{message}»"

    def ngettext(self, singular: str, plural: str, n: int) -> str:
        return f"{MARK}{singular if n == 1 else plural}»"

    def pgettext(self, context: str, message: str) -> str:
        return f"{MARK}{message}»"

    def npgettext(self, context: str, singular: str, plural: str, n: int) -> str:
        return f"{MARK}{singular if n == 1 else plural}»"


class _VisibleText(HTMLParser):
    """Collect the text blocks inside <main>, skipping scripts and styles; inline tags do not split a block."""

    INLINE = frozenset({"a", "small", "span", "strong", "em", "b", "i", "code"})

    def __init__(self) -> None:
        super().__init__()
        self.nodes: list[str] = []
        self._main = 0
        self._skip = 0
        self._buffer: list[str] = []

    def _flush(self) -> None:
        if self._main and self._buffer:
            self.nodes.append("".join(self._buffer))
        self._buffer = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self.INLINE:
            self._flush()
        self._main += tag == "main"
        self._skip += tag in {"script", "style"}
        for name, value in attrs:
            if name in {"aria-label", "title", "placeholder", "alt"} and self._main and value:
                self.nodes.append(value)

    def handle_endtag(self, tag: str) -> None:
        if tag not in self.INLINE:
            self._flush()
        self._main -= tag == "main"
        self._skip -= tag in {"script", "style"}

    def handle_data(self, data: str) -> None:
        if self._main and not self._skip:
            self._buffer.append(data)


def _unprefixed(html: str) -> list[str]:
    parser = _VisibleText()
    parser.feed(html)
    bad = []
    for node in parser.nodes:
        text = node
        while (stripped := re.sub(rf"{MARK}[^{MARK}»]*»", "", text)) != text:  # innermost spans first: they nest
            text = stripped
        for item in (*CATEGORY_LABELS, *DATA, *DEFERRED):
            text = text.replace(item, "")
        if any(char.isalpha() for char in text):
            bad.append(" ".join(node.split()))
    return bad


@pytest.fixture(autouse=True)
def prefixed_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(templating, "get_translations", lambda language: PrefixedTranslations())


def _post(client: TestClient, form_page: str, action: str, **data: Any) -> Any:
    return client.post(action, data={"csrf_token": csrf_from(client, form_page), **data})


def test_setup_and_its_validation_errors_are_translated(client: TestClient) -> None:
    page = client.get("/setup")
    assert _unprefixed(page.text) == []

    failed = _post(client, "/setup", "/setup", username=" ", password="short")  # noqa: S106
    assert failed.status_code == 422
    assert f"{MARK}Enter a username.»" in failed.text
    assert f"{MARK}Use at least 12 characters.»" in failed.text
    assert _unprefixed(failed.text) == []


def test_signin_and_its_failure_message_are_translated(account: TestClient) -> None:
    assert _unprefixed(account.get("/signin").text) == []

    failed = _post(account, "/signin", "/signin", username="researcher", password="wrong", next="/")  # noqa: S106
    assert failed.status_code == 401
    assert f"{MARK}Sign-in failed.»" in failed.text
    assert _unprefixed(failed.text) == []


@pytest.mark.parametrize(
    "path", ["/", "/profile", "/claims", "/imports/new", "/drafts", "/feedback", "/settings", "/schedule", "/status"]
)
def test_signed_in_pages_have_no_unprefixed_text(signed_in: TestClient, path: str) -> None:
    page = signed_in.get(path)
    assert page.status_code == 200
    assert _unprefixed(page.text) == []


def test_form_results_are_translated_like_the_page_around_them(signed_in: TestClient) -> None:
    claims = _post(signed_in, "/claims", "/claims", text="The widget constant is seven.", disclosure_ack="yes")
    assert f"{MARK}Research claim saved»" in claims.text
    assert _unprefixed(claims.text) == []

    settings = _post(signed_in, "/settings", "/settings", daily_budget_usd="x")
    assert settings.status_code == 422
    assert f"{MARK}Enter a budget in USD of zero or more, for example 2.00.»" in settings.text
    assert _unprefixed(settings.text) == []

    saved = _post(signed_in, "/schedule", "/schedule", **{"run_times[]": "06:00", "time_zone": "UTC"})
    assert f"{MARK}Schedule saved.»" in saved.text
    assert _unprefixed(saved.text) == []

    bad = _post(signed_in, "/schedule", "/schedule", **{"run_times[]": "xx", "time_zone": "Nowhere/Land"})
    assert f"{MARK}Choose a valid time zone.»" in bad.text
    assert _unprefixed(bad.text) == []

    missed = _post(signed_in, "/feedback", "/feedback/missed", arxiv_id="nope", note="")
    assert f"{MARK}identifier not valid»" in missed.text
    assert _unprefixed(missed.text) == []


def test_draft_and_import_fragments_are_translated(signed_in: TestClient) -> None:
    pdf = b"%PDF-1.4\n% not really readable\n"
    upload = signed_in.post(
        "/drafts",
        data={"csrf_token": csrf_from(signed_in, "/drafts")},
        files={"file": ("draft-v3.pdf", pdf, "application/pdf")},
    )
    detail = signed_in.get(upload.headers["location"])
    assert _unprefixed(detail.text) == []
    assert _unprefixed(signed_in.get("/drafts").text) == []

    started = _post(
        signed_in, "/imports/new", "/imports", arxiv_ids="2401.00001", confirmed="1", confirmed_upper="unknown"
    )
    status = signed_in.get(started.headers["location"], headers={"HX-Request": "true"})
    assert f"{MARK}Import running.»" in status.text
    assert _unprefixed(f"<main>{status.text}</main>") == []


def test_feedback_fragments_are_translated() -> None:
    translations = PrefixedTranslations()
    environment = build_environment()
    environment.install_gettext_callables(  # type: ignore[attr-defined]
        translations.gettext,
        translations.ngettext,
        newstyle=True,
        pgettext=translations.pgettext,
        npgettext=translations.npgettext,
    )
    entry = environment.get_template("entry_feedback.html").render(
        screening_id=1,
        verdict_id=1,
        mark=None,
        csrf_token="token",  # noqa: S106
        error=translations.gettext("mark not valid"),
    )
    verdict = environment.get_template("verdict_feedback.html").render(
        verdict_id=1,
        mark=None,
        csrf_token="token",  # noqa: S106
        error=None,  # noqa: S106
    )
    assert re.search(r"«Relevant»", entry) and re.search(r"«Not relevant»", entry)
    assert re.search(r"«Agree»", verdict) and re.search(r"«Disagree»", verdict)


def _job(status: str, job_type: str, **fields: Any) -> Job:
    return Job(
        type=job_type,
        payload="{}",
        idempotency_key=None,
        status=status,
        attempts=5,
        max_attempts=5,
        next_run_at="2026-11-27T22:00:00Z",
        created_at="2026-11-27T22:00:00Z",
        **fields,
    )


def test_status_page_branches_are_translated(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        session.add_all(
            [
                Announcement(
                    announce_date="2026-11-27",
                    category="cs.AI",
                    status="processing",
                    attempts=0,
                    last_error=None,
                    published_at="2026-11-27T01:00:00Z",
                    ready_at="2026-11-27T02:12:00Z",
                    created_at="2026-11-27T01:00:00Z",
                ),
                _job(
                    "failed", "extract_draft", last_error="boom: upstream said no", finished_at="2026-11-27T22:00:00Z"
                ),
                _job("queued", "analyse_paper", paused_reason="signed_out"),
                _job(
                    "done",
                    "screen",
                    scheduled_for="2026-11-27T05:30:00Z",
                    locked_at="2026-11-27T09:00:00Z",
                    finished_at="2026-11-27T09:00:00Z",
                ),
            ]
        )

    page = signed_in.get("/status").text

    assert f"{MARK}extract draft»" in page
    assert f"{MARK}1 job paused: {MARK}the subscription sign-in expired»; resumes Fri, 27 November, 22:00.»" in page
    assert f"{MARK}the subscription sign-in expired»" in page
    assert "in 1 hr 12 min" in page
    assert "extract_draft" not in page
    assert _unprefixed(page) == []


def test_claim_sources_show_labels_not_stored_identifiers(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add_all(
            Claim(
                text=f"The widget constant is seven ({source}).",
                source=source,
                source_ref=None,
                created_at="2026-11-27T00:00:00Z",
                updated_at="2026-11-27T00:00:00Z",
            )
            for source in ("manual", "own_paper", "draft")
        )

    page = signed_in.get("/claims").text

    assert f"{MARK}own paper»" in page
    assert "Source: own_paper" not in page
    assert "own_paper" not in re.sub(r"\(own_paper\)", "", page)


def test_untranslated_text_falls_back_to_english(signed_in: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(templating, "get_translations", lambda language: Translations())
    page = signed_in.get("/settings", cookies={"lang": "uk"})

    assert 'lang="uk"' in page.text
    assert "Settings" in page.text
