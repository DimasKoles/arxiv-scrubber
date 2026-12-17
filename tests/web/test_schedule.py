"""Schedule page tests (AC-12 and AC-15)."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import Action, Announcement, AnnouncementPaper, Job, Paper, Setting

from .web_helpers import confirm_dialog, csrf_from, fixed_estimate, require_confirmation


def test_schedule_page_shows_local_arxiv_times_and_browser_time_zone_prefill(signed_in: TestClient) -> None:
    response = signed_in.get("/schedule")

    assert response.status_code == 200
    assert "Daily run times" in response.text
    assert "Next planned run" in response.text
    assert "arXiv announces Sunday through Thursday evenings at 20:00 US Eastern" in response.text
    assert "The feed usually refreshes after midnight US Eastern" in response.text
    assert "There are no announcements on Friday or Saturday evenings" in response.text
    assert "Holidays can shift this schedule" in response.text
    assert "Intl.DateTimeFormat().resolvedOptions().timeZone" in response.text


def test_run_now_has_an_indeterminate_progress_line_and_disables_submission(signed_in: TestClient) -> None:
    page = signed_in.get("/schedule")

    assert "data-submit-progress" in page.text
    assert "disabled = true" in page.text
    assert '<progress aria-label="Run now"></progress>' in page.text


def test_schedule_saves_sorted_run_times_and_time_zone(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    response = signed_in.post(
        "/schedule",
        data={
            "csrf_token": csrf_from(signed_in, "/schedule"),
            "run_times[]": ["17:00", "05:30"],
            "time_zone": "Europe/Kyiv",
        },
    )

    assert response.status_code == 200
    assert "Schedule saved." in response.text
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        assert json.loads(settings.run_times) == ["05:30", "17:00"]
        assert settings.time_zone == "Europe/Kyiv"


def test_schedule_normalizes_an_iana_alias_and_previews_its_next_run(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    saved = signed_in.post(
        "/schedule",
        data={"csrf_token": csrf_from(signed_in, "/schedule"), "run_times[]": ["05:30"], "time_zone": "Europe/Kiev"},
    )
    preview = signed_in.get("/schedule/next-run", params={"run_times[]": "05:30", "time_zone": "Europe/Kiev"})

    assert saved.status_code == 200 and "Europe/Kiev" not in saved.text
    assert preview.status_code == 200 and "Next planned run:" in preview.text
    with sessions() as session:
        assert session.get(Setting, 1).time_zone == "Europe/Kyiv"  # type: ignore[union-attr]


def test_schedule_page_shows_arxiv_times_and_next_run_in_saved_time_zone(signed_in: TestClient) -> None:
    response = signed_in.post(
        "/schedule",
        data={
            "csrf_token": csrf_from(signed_in, "/schedule"),
            "run_times[]": ["17:00"],
            "time_zone": "Europe/Kyiv",
        },
    )

    assert response.status_code == 200
    # 20:00 US Eastern is 02:00 or 03:00 in Kyiv depending on which side of a DST change it falls.
    assert re.search(
        r"Announcement: \w+, \d{2} \w+ at 0[23]:00 EES?T; feed: \w+, \d{2} \w+ at 0[67]:00 EES?T", response.text
    )
    assert re.search(r"Next planned run</h2>\s*<p>[^<]*at 17:00 EES?T", response.text)


@pytest.mark.parametrize("zone", ["", "   ", "../etc/passwd", "/etc/localtime"])
def test_schedule_rejects_malformed_time_zone(
    signed_in: TestClient, sessions: sessionmaker[Session], zone: str
) -> None:
    response = signed_in.post(
        "/schedule",
        data={"csrf_token": csrf_from(signed_in, "/schedule"), "run_times[]": ["05:30"], "time_zone": zone},
    )

    assert response.status_code == 422
    assert "Choose a valid time zone." in response.text
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        assert settings.time_zone == "UTC"


@pytest.mark.parametrize(
    "run_times",
    [[], [""], ["05:30", "06:30", "07:30", "08:30", "09:30"], ["25:00"], ["12:60"]],
)
def test_schedule_rejects_wrong_count_or_clock(
    signed_in: TestClient, sessions: sessionmaker[Session], run_times: list[str]
) -> None:
    response = signed_in.post(
        "/schedule",
        data={"csrf_token": csrf_from(signed_in, "/schedule"), "run_times[]": run_times, "time_zone": "UTC"},
    )

    assert response.status_code == 422
    assert "run time" in response.text
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        assert settings.run_times == '["05:30"]'


def test_schedule_rejects_duplicate_or_invalid_run_times(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    duplicate = signed_in.post(
        "/schedule",
        data={
            "csrf_token": csrf_from(signed_in, "/schedule"),
            "run_times[]": ["05:30", "05:30"],
            "time_zone": "UTC",
        },
    )
    invalid = signed_in.post(
        "/schedule",
        data={
            "csrf_token": csrf_from(signed_in, "/schedule"),
            "run_times[]": ["nope"],
            "time_zone": "Not/A_Time_Zone",
        },
    )

    assert duplicate.status_code == 422
    assert "Run times must be different." in duplicate.text
    assert invalid.status_code == 422
    assert "Enter each run time as HH:MM." in invalid.text
    assert "Choose a valid time zone." in invalid.text
    with sessions() as session:
        settings = session.get(Setting, 1)
        assert settings is not None
        assert settings.run_times == '["05:30"]'
        assert settings.time_zone == "UTC"


def test_run_now_moves_waiting_screen_jobs_up(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        announcement = Announcement(
            announce_date="2026-01-01",
            category="cs.AI",
            source="rss",
            status="processing",
            attempts=0,
            last_error=None,
            published_at=None,
            ready_at=None,
            created_at="2026-01-01T00:00:00Z",
        )
        paper = Paper(
            arxiv_id="2601.00001",
            latest_version=1,
            title="A paper",
            abstract="",
            authors="[]",
            categories="[]",
            submitted_at=None,
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
        )
        session.add_all((announcement, paper))
        session.flush()
        session.add(AnnouncementPaper(announcement_id=announcement.id, paper_id=paper.id, kind="new"))
        session.add(
            Job(
                type="screen",
                payload=f'{{"announcement_id": {announcement.id}}}',
                idempotency_key=None,
                status="queued",
                attempts=0,
                max_attempts=5,
                next_run_at="2030-01-01T00:00:00Z",
                locked_at=None,
                last_error=None,
                paused_reason=None,
                scheduled_for="2030-01-01T00:00:00Z",
                created_at="2026-01-01T00:00:00Z",
                finished_at=None,
            )
        )

    response = signed_in.post(
        "/schedule/run-now",
        data={"csrf_token": csrf_from(signed_in, "/schedule"), "confirmed": "1", "confirmed_upper": "unknown"},
    )

    assert response.status_code == 200
    assert "Run now started 1 announcement with 1 paper." in response.text
    assert 'href="/status#running"' in response.text
    with sessions() as session:
        job = session.query(Job).one()
        assert job.next_run_at < "2030-01-01T00:00:00Z"
        action = session.scalar(select(Action))
        assert action is not None
        assert (action.kind, action.trigger, job.action_id) == ("run_now", "button", action.id)


def test_run_now_with_nothing_waiting_closes_its_action(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    signed_in.post(
        "/schedule/run-now",
        data={"csrf_token": csrf_from(signed_in, "/schedule"), "confirmed": "1", "confirmed_upper": "unknown"},
    )

    with sessions() as session:
        action = session.scalar(select(Action))
    assert action is not None
    assert (action.kind, action.outcome, action.unit_count) == ("run_now", "finished", 0)


def test_visitor_only_reaches_signin_for_schedule(account: TestClient) -> None:
    page = account.get("/schedule", follow_redirects=True)
    change = account.post("/schedule/run-now")
    save = account.post("/schedule", data={"run_times[]": ["05:30"], "time_zone": "UTC"})

    assert page.url.path == "/signin"
    assert "Sign in" in page.text
    assert "Daily run times" not in page.text
    assert change.status_code == 303
    assert change.headers["location"] == "/signin"
    assert save.status_code == 303
    assert save.headers["location"] == "/signin"


def test_schedule_does_not_repeat_form_actions_as_progress_links(signed_in: TestClient) -> None:
    response = signed_in.get("/schedule")

    assert response.status_code == 200
    assert 'class="progress-steps"' not in response.text


def test_confirming_run_now_shows_what_started(
    signed_in: TestClient, sessions: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arxiv_scrubber.web.schedule.estimate", lambda *args, **kwargs: fixed_estimate(high=100))
    require_confirmation(sessions)
    asked = signed_in.post("/schedule/run-now", data={"csrf_token": csrf_from(signed_in, "/schedule")})
    assert 'id="spend-confirmation"' in asked.text

    confirmed = confirm_dialog(signed_in, asked.text, htmx=False)

    assert confirmed.status_code == 200
    assert 'id="spend-confirmation"' not in confirmed.text
    with sessions() as session:
        action = session.scalar(select(Action))
    assert action is not None and action.kind == "run_now"
