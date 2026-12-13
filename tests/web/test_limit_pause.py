"""Free-connection limit states on the review, estimate and digest pages."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Announcement,
    Job,
    Review,
    RoleBinding,
    SpendEntry,
)
from arxiv_scrubber.services.connections import limit_pauses

STAMP = "2026-01-01T00:00:00Z"
FAR = "2999-01-01T00:00:00Z"


def _connection(
    session: Session,
    connection_id: int,
    preset: str,
    label: str,
    *,
    until: str | None = None,
    cost_class: str = "free",
) -> None:
    session.add(
        AIConnection(
            id=connection_id,
            kind="api",
            preset=preset,
            label=label,
            base_url=None,
            api_key="key",
            cost_class=cost_class,
            status="working",
            last_error=None,
            tested_at=None,
            unavailable_until=until,
            created_at=STAMP,
        )
    )
    session.flush()


def _bind_roles(session: Session, connection_id: int) -> None:
    for role in ("reading", "judging"):
        session.add(RoleBinding(role=role, connection_id=connection_id, model="m", evaluated=1))


def _exhausted_free_key(session: Session, *, spare: bool) -> None:
    _connection(session, 1, "openrouter_free", "free open router", until=FAR)
    _bind_roles(session, 1)
    if spare:
        _connection(session, 2, "gemini", "Gemini key")


def _retrying_review(session: Session) -> int:
    review = Review(
        period_start="2026-01-01",
        period_end="2026-01-31",
        status="running",
        estimate_papers=229,
        estimate_low_micros=0,
        estimate_high_micros=0,
        created_at=STAMP,
    )
    session.add(review)
    session.flush()
    session.add(
        Job(
            type="review_run",
            payload=json.dumps({"review_id": review.id, "categories": [], "step": 0}),
            status="queued",
            attempts=1,
            max_attempts=5,
            next_run_at="2026-01-01T00:04:00Z",
            last_error="ModelRoleUnavailable",
            created_at=STAMP,
        )
    )
    return review.id


def test_review_page_names_the_exhausted_connection_and_offers_the_spare_as_backup(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _exhausted_free_key(session, spare=True)
        review_id = _retrying_review(session)

    text = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"}).text

    assert "The daily limit of free open router is reached; work continues at" in text
    assert 'action="/connections/2/roles/judging/add-suggested-backup"' in text
    assert "Use Gemini key as backup" in text
    assert "Last attempt failed" not in text


def test_review_page_without_a_spare_connection_offers_to_add_one(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _exhausted_free_key(session, spare=False)
        review_id = _retrying_review(session)

    text = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"}).text

    assert "The daily limit of free open router is reached" in text
    assert "add-suggested-backup" not in text
    assert 'href="/connections"' in text and "Add another connection" in text


def test_review_page_points_to_the_roles_page_when_a_working_connection_is_not_a_safe_backup(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "free open router", until=FAR)
        _bind_roles(session, 1)
        _connection(session, 2, "gemini", "Gemini key", cost_class="priced")
        review_id = _retrying_review(session)

    text = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"}).text

    assert "Gemini key is connected but not used as a backup." in text
    assert 'href="/connections/roles"' in text and "Configure backup" in text
    assert "add-suggested-backup" not in text
    assert "Add another connection" not in text


def test_status_explains_guarded_free_key_spend(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        _connection(session, 1, "gemini", "Gemini key", cost_class="priced")
        _bind_roles(session, 1)

    text = signed_in.get("/status").text

    assert "Spend today" in text
    assert (
        "counted at list price against the daily budget as a safety limit; on a free-tier key no money is charged"
        in text
    )


def test_status_has_no_free_key_note_when_a_paid_connection_is_bound(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _connection(session, 1, "openai", "OpenAI", cost_class="priced")
        _bind_roles(session, 1)

    assert "safety limit; on a free-tier key" not in signed_in.get("/status").text


def test_review_page_keeps_the_generic_retry_line_while_connections_work(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "free open router")
        _bind_roles(session, 1)
        review_id = _retrying_review(session)

    text = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"}).text

    assert "Last attempt failed" in text
    assert "daily limit" not in text


def test_digest_pause_offers_the_spare_connection(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        _exhausted_free_key(session, spare=True)
        announcement = Announcement(
            category="astro-ph.CO",
            announce_date="2026-11-25",
            status="processing",
            attempts=0,
            last_error=None,
            published_at=STAMP,
            created_at=STAMP,
        )
        session.add(announcement)
        session.flush()
        session.add(
            Job(
                type="screen",
                payload=json.dumps({"announcement_id": announcement.id}),
                status="queued",
                attempts=0,
                max_attempts=5,
                next_run_at="2026-11-26T07:30:00Z",
                paused_reason="limit_reached",
                created_at=STAMP,
            )
        )

    text = signed_in.get("/digest/2026-11-25").text

    assert "The daily limit of free open router is reached" in text
    assert "Use Gemini key as backup" in text


def test_estimate_warns_when_expected_calls_exceed_the_free_daily_requests_left(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "free open router")
        _bind_roles(session, 1)
        session.add(RoleBinding(role="judging_analysis", connection_id=1, model="m", evaluated=1))
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-31",
            status="awaiting_confirmation",
            estimate_papers=400,
            estimate_low_micros=0,
            estimate_high_micros=0,
            created_at=STAMP,
        )
        session.add(review)
        session.flush()
        review_id = review.id

    text = signed_in.get(f"/review/{review_id}").text

    assert "only about 50 of its free daily requests are left today" in text
    assert 'href="/review/start"' in text


def test_estimate_without_a_known_free_limit_or_with_enough_requests_has_no_warning(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        _connection(session, 1, "gemini", "Gemini key")
        _bind_roles(session, 1)
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-31",
            status="awaiting_confirmation",
            estimate_papers=400,
            estimate_low_micros=0,
            estimate_high_micros=0,
            created_at=STAMP,
        )
        session.add(review)
        session.flush()
        review_id = review.id

    assert "free daily requests are left" not in signed_in.get(f"/review/{review_id}").text


def test_estimate_counts_the_free_requests_already_used_today(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    from datetime import UTC, datetime

    today = datetime.now(UTC).date().isoformat()
    with sessions.begin() as session:
        _connection(session, 1, "openrouter_free", "free open router")
        _bind_roles(session, 1)
        review = Review(
            period_start="2026-01-01",
            period_end="2026-01-31",
            status="awaiting_confirmation",
            estimate_papers=240,
            estimate_low_micros=0,
            estimate_high_micros=0,
            created_at=STAMP,
        )
        session.add(review)
        session.flush()
        review_id = review.id
        session.add_all(
            SpendEntry(
                day=today,
                stage="judge",
                connection_id=1,
                model="m",
                cost_class="free",
                reserved_micros=0,
                actual_micros=0,
                status="settled",
                created_at=STAMP,
            )
            for _ in range(48)
        )

    text = signed_in.get(f"/review/{review_id}").text

    assert "only about 2 of its free daily requests are left today" in text


def test_estimating_review_says_it_waits_for_the_queue(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    with sessions.begin() as session:
        review = Review(period_start="2026-01-01", period_end="2026-01-31", status="estimating", created_at=STAMP)
        session.add(review)
        session.flush()
        review_id = review.id
        session.add(
            Job(
                type="screen",
                payload="{}",
                status="running",
                attempts=1,
                max_attempts=5,
                next_run_at=STAMP,
                locked_at=STAMP,
                created_at=STAMP,
            )
        )
        session.add(
            Job(
                type="review_estimate",
                payload=json.dumps({"review_id": review_id}),
                status="queued",
                attempts=0,
                max_attempts=5,
                next_run_at="2026-01-01T00:00:05Z",
                created_at=STAMP,
            )
        )

    text = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"}).text

    assert "Waiting for the queue: earlier announcements are being processed." in text


def test_estimating_review_with_a_free_queue_shows_no_queue_text(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    with sessions.begin() as session:
        review = Review(period_start="2026-01-01", period_end="2026-01-31", status="estimating", created_at=STAMP)
        session.add(review)
        session.flush()
        review_id = review.id
        session.add(
            Job(
                type="review_estimate",
                payload=json.dumps({"review_id": review_id}),
                status="queued",
                attempts=0,
                max_attempts=5,
                next_run_at=STAMP,
                created_at=STAMP,
            )
        )

    text = signed_in.get(f"/review/{review_id}/status", headers={"HX-Request": "true"}).text

    assert "Waiting for the queue" not in text


def test_limit_pauses_report_only_roles_whose_every_working_connection_refuses(
    sessions: sessionmaker[Session],
) -> None:
    with sessions.begin() as session:
        _exhausted_free_key(session, spare=True)
    with sessions() as session:
        pauses = limit_pauses(session)

    assert [(pause.role, pause.label, pause.suggestion_id) for pause in pauses] == [
        ("reading", "free open router", 2),
        ("judging", "free open router", 2),
    ]
    with sessions.begin() as session:
        session.get(AIConnection, 1).unavailable_until = None  # type: ignore[union-attr]
    with sessions() as session:
        assert limit_pauses(session) == []
