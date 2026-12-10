"""The shared layout and component macros render and escape untrusted text."""

from __future__ import annotations

from types import SimpleNamespace

from arxiv_scrubber.web.templating import build_environment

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
        id=4, claim_text=PAYLOAD, label=PAYLOAD, quote=PAYLOAD, paper_version=2, stale_reason=PAYLOAD, mark=None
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
        {{ feedback_buttons("x", "/x/1", (("a", payload),), "a", "tok") }}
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


def test_top_nav_is_visible_without_opening_a_disclosure_on_desktop() -> None:
    html = _render('{% from "components/layout.html" import top_nav %}{{ top_nav("tok", next_path="/search") }}')

    assert "<details" not in html
    assert 'type="checkbox"' in html
    assert 'href="/search" aria-current="page"' in html


def test_polling_fragment_stops_polling_when_the_job_is_finished() -> None:
    html = _render(
        '{% from "components/polling_fragment.html" import polling_fragment %}'
        '{% call polling_fragment("job", "/job", false) %}done{% endcall %}'
    )
    assert "hx-trigger" not in html
    assert "done" in html
