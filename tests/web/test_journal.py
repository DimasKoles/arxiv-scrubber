"""Activity journal page: rows, totals, states, invalid periods and access (AC-01, AC-15, AC-16)."""

from __future__ import annotations

from html import unescape
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    CallPaper,
    JobEvent,
    Paper,
    PaperVersion,
    Review,
    SpendEntry,
)

PERIOD = "from=2026-01-10&to=2026-01-10"
URL = "https://openrouter.ai/api/v1/chat/completions"


def _paper(session: Session, title: str = "Kalman filters") -> None:
    session.add(
        Paper(
            id=1,
            arxiv_id="2401.01234",
            latest_version=1,
            title=title,
            abstract="a",
            authors="[]",
            categories="[]",
            created_at="n",
            updated_at="n",
        )
    )
    session.add(PaperVersion(id=11, paper_id=1, version=1, created_at="n"))


def _entry(session: Session, entry_id: int, **values: object) -> None:
    fields: dict[str, object] = {
        "id": entry_id,
        "day": "2026-01-10",
        "stage": "judge",
        "model": "model-x",
        "action_id": 1,
        "connection_id": 1,
        "connection_label": "OpenRouter",
        "provider_url": URL,
        "cost_class": "priced",
        "cost_source": "reported",
        "reserved_micros": 5_000,
        "actual_micros": 2_100,
        "input_tokens": 4120,
        "output_tokens": 310,
        "duration_ms": 1800,
        "outcome": "ok",
        "composition": '[["abstract",8,9600]]',
        "status": "settled",
        "created_at": f"2026-01-10T05:{entry_id:02d}:00Z",
    }
    fields.update(values)
    session.add(SpendEntry(**fields))


def _seed(sessions: sessionmaker[Session], **entry: object) -> None:
    with sessions.begin() as session:
        _paper(session)
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="compatible",
                label="OpenRouter",
                cost_class="priced",
                status="working",
                created_at="n",
            )
        )
        session.add(Action(id=1, kind="digest_run", trigger="schedule", started_at="2026-01-10T05:00:00Z"))
        session.flush()
        _entry(session, 1, **entry)
        session.flush()
        session.add(CallPaper(spend_entry_id=1, paper_version_id=11))


def test_visitor_is_sent_to_sign_in_and_sees_nothing(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed(sessions)
    signed_in.cookies.clear()

    for path in ("/journal", f"/journal?{PERIOD}"):
        response = signed_in.get(path)

        assert response.status_code == 303
        assert response.headers["location"].startswith("/signin")
        assert "2401.01234" not in response.text
    for path in ("/journal", f"/journal?{PERIOD}"):
        response = signed_in.get(path, headers={"HX-Request": "true"})

        assert response.headers.get("HX-Redirect") == "/signin"
        assert "2401.01234" not in response.text


def test_row_shows_every_field_of_the_call(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed(sessions, provider_url=URL + "?key=SECRET")

    page = signed_in.get(f"/journal?{PERIOD}")

    assert page.status_code == 200
    text = page.text
    assert "2026-01-10 05:01:00 UTC" in text
    assert "Digest run" in text
    assert "2401.01234" in text and "Kalman filters" in text
    assert "OpenRouter" in text and "model-x" in text
    assert URL in text and "SECRET" not in text
    assert "abstract ×8, 9600 characters" in text
    assert "in 4120" in text and "out 310" in text
    assert "0.0021 USD" in text and "reported by the provider" in text
    assert "1.8 s" in text and "ok" in text
    assert 'href="/journal"' in text


def test_export_link_keeps_the_current_filters(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed(sessions)

    page = signed_in.get(
        "/journal?from=2026-01-10&to=2026-01-10&action=digest_run&action_id=1&model=model-x"
        "&connection=1&outcome=ok&paper=1&legacy=1&after=ignored"
    )

    assert page.status_code == 200
    export_url = next(
        unescape(link.split('"', 2)[1]) for link in page.text.split() if link.startswith('href="/journal/export?')
    )
    assert urlparse(export_url).path == "/journal/export"
    assert parse_qs(urlparse(export_url).query) == {
        "from": ["2026-01-10"],
        "to": ["2026-01-10"],
        "action": ["digest_run"],
        "action_id": ["1"],
        "model": ["model-x"],
        "connection": ["1"],
        "outcome": ["ok"],
        "paper": ["1"],
        "legacy": ["1"],
    }


def test_rows_are_newest_first_and_totals_keep_money_apart_from_quota(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed(sessions)
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=2,
                kind="api",
                preset="compatible",
                label="Gemini free",
                cost_class="free",
                status="working",
                created_at="n",
            )
        )
        session.flush()
        _entry(
            session,
            2,
            connection_id=2,
            connection_label="Gemini free",
            cost_class="free",
            cost_source=None,
            actual_micros=0,
        )

    text = signed_in.get(f"/journal?{PERIOD}").text

    assert text.index("05:02:00") < text.index("05:01:00")
    assert "Money: 0.0021 USD" in text
    assert "1 call counted, not priced" in text
    assert "counted, not priced</small>" in text


def test_title_markup_is_shown_as_text(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        _paper(session, "<script>alert(1)</script> & more")
    _seed_without_paper(sessions)

    text = signed_in.get(f"/journal?{PERIOD}").text

    assert "<script>alert(1)" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text


def _seed_without_paper(sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="compatible",
                label="OpenRouter",
                cost_class="priced",
                status="working",
                created_at="n",
            )
        )
        session.add(Action(id=1, kind="digest_run", trigger="schedule", started_at="2026-01-10T05:00:00Z"))
        session.flush()
        _entry(session, 1)
        session.flush()
        session.add(CallPaper(spend_entry_id=1, paper_version_id=11))


def test_question_draft_and_review_objects_never_reveal_text_or_file_names(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        session.add(
            AIConnection(
                id=1,
                kind="api",
                preset="compatible",
                label="OpenRouter",
                cost_class="priced",
                status="working",
                created_at="n",
            )
        )
        session.add(Review(id=3, period_start="2025-12-01", period_end="2025-12-31", status="done", created_at="n"))
        session.add_all(
            [
                Action(
                    id=1,
                    kind="paper_question",
                    trigger="button",
                    object_kind="question",
                    started_at="2026-01-10T05:00:00Z",
                ),
                Action(
                    id=2,
                    kind="draft_extraction",
                    trigger="button",
                    object_kind="draft",
                    object_id=7,
                    started_at="2026-01-10T05:00:00Z",
                ),
                Action(
                    id=3,
                    kind="initial_review",
                    trigger="button",
                    object_kind="review",
                    object_id=3,
                    started_at="2026-01-10T05:00:00Z",
                ),
                Action(
                    id=4,
                    kind="connection_test",
                    trigger="button",
                    object_kind="connection",
                    object_id=1,
                    started_at="2026-01-10T05:00:00Z",
                ),
            ]
        )
        session.flush()
        for number in range(1, 5):
            _entry(session, number, action_id=number, composition=None)

    text = signed_in.get(f"/journal?{PERIOD}").text

    assert "Question asked 2026-01-10 05:00:00 UTC" in text
    assert "Draft 7" in text
    assert "Initial review 2025-12-01 – 2025-12-31" in text
    assert "Connection OpenRouter" in text


def test_every_cost_source_is_worded(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed(sessions, cost_source="estimate")
    with sessions.begin() as session:
        _entry(session, 2, status="released", outcome="interrupted", actual_micros=None)

    text = signed_in.get(f"/journal?{PERIOD}").text

    assert "estimate — the provider gave no price" in text
    assert "interrupted — the provider may have billed it, not included in the total" in text


def test_empty_period_shows_the_empty_state_and_a_link_to_today(signed_in: TestClient) -> None:
    text = signed_in.get(f"/journal?{PERIOD}").text

    assert "Nothing ran in this period." in text
    assert "Show today" in text


def test_rows_before_the_journal_are_a_separate_group_with_their_stage(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed(sessions)
    with sessions.begin() as session:
        _entry(session, 2, action_id=None, stage="extract")

    text = signed_in.get(f"/journal?{PERIOD}").text
    legacy = signed_in.get(f"/journal?{PERIOD}&legacy=1").text

    assert "Recorded before the journal" in text
    assert "extract" in text
    assert "Digest run" in text
    assert "2401.01234" not in legacy
    assert "Recorded before the journal · extract" in legacy


def test_job_events_of_the_period_are_listed(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed(sessions)
    with sessions.begin() as session:
        session.add(JobEvent(action_id=1, job_type="screen", kind="interrupted", at="2026-01-10T05:40:00Z"))

    text = signed_in.get(f"/journal?{PERIOD}").text

    assert "Job events" in text
    assert "interrupted" in text


def test_a_period_after_its_end_keeps_the_previous_rows_and_names_the_date(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed(sessions)

    response = signed_in.get("/journal?from=2026-01-12&to=2026-01-10&prev_from=2026-01-10&prev_to=2026-01-10")

    assert response.status_code == 422
    assert "2401.01234" in response.text
    assert "The &#34;From&#34; date is after the &#34;To&#34; date" in response.text
    assert 'value="2026-01-12"' in response.text


def test_a_period_wholly_in_the_future_is_rejected_with_a_message(signed_in: TestClient) -> None:
    response = signed_in.get("/journal?from=2999-01-01&to=2999-01-02", headers={"HX-Request": "true"})

    assert response.status_code == 422
    assert "The period lies in the future" in response.text
    assert "<html" not in response.text


def test_an_unreadable_date_is_rejected_with_a_message(signed_in: TestClient) -> None:
    response = signed_in.get("/journal?from=yesterday&to=2026-01-10")

    assert response.status_code == 422
    assert "as dates" in response.text


def test_filters_narrow_the_rows_and_the_fragment_has_no_page_shell(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed(sessions)
    with sessions.begin() as session:
        _entry(session, 2, model="model-y", action_id=1)

    fragment = signed_in.get(f"/journal?{PERIOD}&model=model-y", headers={"HX-Request": "true"})

    assert fragment.status_code == 200
    assert "<html" not in fragment.text
    assert "model-y" in fragment.text
    assert "05:01:00" not in fragment.text
