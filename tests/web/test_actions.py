"""Action summary page and polling fragment (SCR-02)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Action, Draft, Job, JobEvent, Search, SpendEntry
from arxiv_scrubber.services.actions import summary

from .test_category_picker import compiled_catalogs  # noqa: F401 - pytest fixture imported for this module


def _action(sessions: sessionmaker[Session], **values: object) -> int:
    fields: dict[str, object] = {
        "kind": "analyse_now",
        "trigger": "button",
        "started_at": "2026-12-17T05:31:00Z",
        "finished_at": "2026-12-17T05:52:00Z",
        "outcome": "finished",
    }
    with sessions() as session:
        action = Action(**{**fields, **values})
        session.add(action)
        session.commit()
        return action.id


def _call(sessions: sessionmaker[Session], action_id: int | None, **values: object) -> None:
    fields: dict[str, object] = {
        "day": "2026-12-17",
        "stage": "analyse",
        "action_id": action_id,
        "connection_label": "OpenRouter",
        "model": "model-x",
        "cost_class": "priced",
        "cost_source": "reported",
        "reserved_micros": 5000,
        "actual_micros": 4000,
        "input_tokens": 1200,
        "output_tokens": 300,
        "outcome": "ok",
        "status": "settled",
        "created_at": "2026-12-17T05:32:00Z",
        "settled_at": "2026-12-17T05:32:01Z",
    }
    with sessions() as session:
        session.add(SpendEntry(**{**fields, **values}))
        session.commit()


def _event(sessions: sessionmaker[Session], action_id: int, kind: str, at: str, reason: str | None = None) -> None:
    with sessions() as session:
        session.add(JobEvent(action_id=action_id, job_type="analyse_paper", kind=kind, reason_key=reason, at=at))
        session.commit()


def test_summary_is_private(account: TestClient) -> None:
    assert account.get("/actions/1").status_code == 303
    assert account.get("/actions/1/status").status_code == 303


def test_unknown_action_is_not_found(signed_in: TestClient) -> None:
    assert signed_in.get("/actions/999").status_code == 404
    assert signed_in.get("/actions/999/status").status_code == 404


def test_finished_summary_counts_every_journal_row_and_links_exactly_this_action(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(sessions)
    other = _action(sessions, kind="analyse_now")
    _call(sessions, action_id)
    _call(sessions, action_id, attempt_kind="retry", outcome="provider_error", status="settled", actual_micros=0)
    _call(sessions, action_id, attempt_kind="repair")
    _call(
        sessions, action_id, attempt_kind="switch", connection_label="Gemini free", cost_class="free", actual_micros=0
    )
    _call(sessions, other)

    page = signed_in.get(f"/actions/{action_id}")

    assert page.status_code == 200
    assert "Calls: 4" in page.text
    assert "1 retries, 1 repaired replies, 1 switches" in page.text
    assert "model-x · OpenRouter" in page.text and "model-x · Gemini free" in page.text
    assert "in 4,800 / out 1,200" in page.text
    assert "0.0080 USD" in page.text  # two priced settled rows of 4000 micros, in the journal's money format
    assert "1 call counted, not priced" in page.text
    assert f'href="/journal?action_id={action_id}&amp;from=2026-12-17&amp;to=2026-12-17"' in page.text
    assert "kind=" not in page.text


def test_summary_aggregate_matches_ledger_rows(sessions: sessionmaker[Session]) -> None:
    action_id = _action(sessions)
    _call(sessions, action_id)
    _call(sessions, action_id, cost_source="estimate", actual_micros=1000)
    _call(sessions, action_id, status="released", actual_micros=None, outcome="interrupted")
    with sessions() as session:
        found = summary(session, action_id)
    assert found is not None
    assert (found.calls, found.reported_micros, found.estimate_micros, found.money_micros) == (3, 4000, 1000, 5000)
    assert summary(session, 12345) is None


def test_running_action_polls_and_shows_pause(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    action_id = _action(sessions, finished_at=None, outcome=None)
    _event(sessions, action_id, "paused", "2026-12-17T05:40:00Z", "limit_reached")
    with sessions() as session:
        session.add(
            Job(
                type="analyse_paper",
                payload="{}",
                status="queued",
                attempts=0,
                max_attempts=3,
                action_id=action_id,
                next_run_at="2026-12-18T05:00:00Z",
                created_at="2026-12-17T05:31:00Z",
            )
        )
        session.commit()

    fragment = signed_in.get(f"/actions/{action_id}/status", headers={"HX-Request": "true"})

    assert fragment.status_code == 200
    assert f'hx-get="/actions/{action_id}/status"' in fragment.text
    assert "Paused; work continues at" in fragment.text


def test_ended_fragment_stops_polling(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    action_id = _action(sessions)
    fragment = signed_in.get(f"/actions/{action_id}/status")
    assert "hx-get" not in fragment.text
    assert "Finished" in fragment.text


def test_stopped_summary_names_reason_work_done_and_what_happens_next(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(
        sessions, kind="import", outcome="stopped", reason_key="budget_reached", next_step_key="resume_tomorrow"
    )
    _call(sessions, action_id)

    page = signed_in.get(f"/actions/{action_id}").text

    assert "The action stopped: The spending budget was reached." in page
    assert "Work continues tomorrow" in page
    assert "Calls: 1" in page


def test_stopped_summary_without_next_step_says_nothing_follows(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(sessions, outcome="stopped", reason_key="limit_reached")
    assert "Nothing more will happen automatically." in signed_in.get(f"/actions/{action_id}").text


def test_failed_summary_names_step_connection_model_status_and_reason(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(sessions, kind="initial_review", outcome="failed")
    _call(sessions, action_id, stage="judge")
    _call(sessions, action_id, stage="judge", outcome="provider_error", provider_status=503, actual_micros=0)

    page = signed_in.get(f"/actions/{action_id}").text

    assert "The model provider kept failing." in page
    assert "Step: judging papers" in page
    assert "Connection: OpenRouter" in page
    assert "Model: model-x" in page
    assert "Provider status: 503" in page


@pytest.mark.usefixtures("compiled_catalogs")
def test_failed_summary_is_in_the_interface_language(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    action_id = _action(sessions, kind="initial_review", outcome="failed")
    _call(sessions, action_id, outcome="provider_error", provider_status=503, actual_micros=0)

    page = signed_in.get(f"/actions/{action_id}", cookies={"lang": "ru"}).text

    assert 'lang="ru"' in page
    assert "The model provider kept failing." not in page
    assert "Provider status" not in page


def test_interrupted_summary_shows_when_it_was_cut_and_resumed(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(sessions)
    _event(sessions, action_id, "interrupted", "2026-12-17T05:40:00Z")
    _event(sessions, action_id, "started", "2026-12-17T05:41:00Z")

    page = signed_in.get(f"/actions/{action_id}").text

    assert "Interrupted at 05:40 UTC, resumed 05:41 UTC" in page
    assert "may have been billed" in page


def test_summary_renders_quickly_after_the_action_ends(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    action_id = _action(sessions)
    for _ in range(50):
        _call(sessions, action_id)
    started = time.monotonic()
    page = signed_in.get(f"/actions/{action_id}")
    assert page.status_code == 200
    assert time.monotonic() - started < 2


def test_summary_shows_a_sub_cent_amount_like_the_journal_and_omits_a_zero_estimate(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(sessions, kind="connection_test")
    _call(sessions, action_id, actual_micros=8)

    page = signed_in.get(f"/actions/{action_id}")

    assert "Money: 0.000008 USD" in page.text
    assert "reported 0.000008 USD" in page.text
    # The base page loads estimate.js, so check the displayed money detail rather
    # than the full document's asset URLs.
    assert "reported 0.000008 USD · estimate" not in page.text
    assert "$0" not in page.text


def test_summary_shows_a_non_zero_estimate_in_the_same_format(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(sessions)
    _call(sessions, action_id, cost_source="estimate", actual_micros=2_100)

    page = signed_in.get(f"/actions/{action_id}")

    assert "estimate 0.0021 USD" in page.text


def test_journal_rows_link_their_action_summary_and_legacy_rows_stay_plain(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    action_id = _action(sessions, kind="analyse_now")
    _call(sessions, action_id)
    _call(sessions, None, stage="screen")

    text = signed_in.get("/journal?from=2026-12-17&to=2026-12-17").text

    assert f'<a href="/actions/{action_id}">Analyse now</a>' in text
    assert "Recorded before the journal" in text
    assert text.count('href="/actions/') == 1


def test_search_and_draft_pages_link_their_action_summary(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions() as session:
        search = Search(period_start="2026-12-01", period_end="2026-12-10", status="ready", created_at="n")
        draft = Draft(filename="d.pdf", stored_path="d", size_bytes=1, status="done", consent_at="n", created_at="n")
        session.add_all([search, draft])
        session.commit()
        search_id, draft_id = search.id, draft.id
    search_action = _action(sessions, kind="period_search", object_kind="search", object_id=search_id)
    draft_action = _action(sessions, kind="draft_extraction", object_kind="draft", object_id=draft_id)

    search_page = signed_in.get(f"/search/{search_id}")
    search_fragment = signed_in.get(f"/search/{search_id}", headers={"HX-Request": "true"})
    draft_page = signed_in.get(f"/drafts/{draft_id}")

    assert f'<a href="/actions/{search_action}">Show summary</a>' in search_page.text
    assert f'<a href="/actions/{search_action}">Show summary</a>' in search_fragment.text
    assert f'<a href="/actions/{draft_action}">Show summary</a>' in draft_page.text
