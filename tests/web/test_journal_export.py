"""CSV export of the filtered activity journal (AC-14)."""

from __future__ import annotations

import csv
from asyncio import run
from io import StringIO

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker
from starlette.requests import Request

from arxiv_scrubber.adapters.store.models import Paper
from arxiv_scrubber.web.journal import _export_lock, export_journal
from tests.web.test_journal import PERIOD, _entry, _seed


def _csv(response: object) -> list[list[str]]:
    return list(csv.reader(StringIO(response.text)))  # type: ignore[attr-defined]


def test_export_streams_only_the_filtered_rows_and_the_page_columns(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed(sessions)
    with sessions.begin() as session:
        _entry(session, 2, model="model-y")

    response = signed_in.get(f"/journal/export?{PERIOD}&model=model-x")

    assert response.status_code == 200
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert response.headers["content-disposition"] == 'attachment; filename="journal-2026-01-10-2026-01-10.csv"'
    assert _csv(response) == [
        [
            "Time",
            "Action",
            "Concerns",
            "Connection and model",
            "Provider address",
            "Sent",
            "Tokens",
            "Cost",
            "Duration and outcome",
        ],
        [
            "2026-01-10 05:01:00 UTC",
            "Digest run",
            "2401.01234 Kalman filters",
            "OpenRouter · model-x",
            "https://openrouter.ai/api/v1/chat/completions",
            "abstract ×8, 9600 characters",
            "in 4120 · out 310",
            "0.0021 USD (reported by the provider)",
            "1.8 s · ok",
        ],
    ]


def test_export_includes_the_paper_filter(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    _seed(sessions)

    response = signed_in.get(f"/journal/export?{PERIOD}&paper=1")

    assert response.status_code == 200
    assert len(_csv(response)) == 2


def test_export_neutralizes_spreadsheet_formulas_in_untrusted_cells(
    signed_in: TestClient, sessions: sessionmaker[Session]
) -> None:
    _seed(sessions, connection_label="@malicious-connection")
    with sessions.begin() as session:
        paper = session.get(Paper, 1)
        assert paper is not None
        paper.title = '=HYPERLINK("https://example.invalid")'

    response = signed_in.get(f"/journal/export?{PERIOD}")

    assert _csv(response)[1][2] == '2401.01234 \'=HYPERLINK("https://example.invalid")'
    assert _csv(response)[1][3] == "'@malicious-connection · model-x"


def test_second_export_is_refused_while_one_is_running(signed_in: TestClient, sessions: sessionmaker[Session]) -> None:
    assert _export_lock.acquire(blocking=False)
    try:
        response = signed_in.get(f"/journal/export?{PERIOD}")
    finally:
        _export_lock.release()

    assert response.status_code == 303
    page = signed_in.get(response.headers["location"])
    assert "An export is already running. Try again when it finishes." in page.text


def test_export_lock_releases_when_the_response_closes_without_streaming(
    sessions: sessionmaker[Session],
) -> None:
    _seed(sessions)
    request = Request({"type": "http", "query_string": PERIOD.encode(), "headers": []})
    with sessions() as session:
        response = export_journal(request, session)

    assert response.background is not None
    run(response.background())

    with sessions() as session:
        response = export_journal(request, session)
        assert response.status_code == 200
        assert response.background is not None
        run(response.background())


def test_empty_export_is_refused(signed_in: TestClient) -> None:
    response = signed_in.get(f"/journal/export?{PERIOD}")

    assert response.status_code == 303
    page = signed_in.get(response.headers["location"])
    assert "Nothing to export for this filter." in page.text
