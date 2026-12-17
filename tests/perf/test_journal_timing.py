"""Timing guards for the activity journal on the production-scale ledger dataset."""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Event

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.models import CallPaper, SpendEntry
from arxiv_scrubber.services.journal import JournalFilter
from arxiv_scrubber.web import journal as journal_web

from .dataset import Dataset
from .test_overview_timing import QueryTimer, _measure

JOURNAL_PAGE_P95_SECONDS = 1.0
JOURNAL_TOTALS_P95_SECONDS = 2.0
JOURNAL_EXPORT_SECONDS = 60.0

pytestmark = pytest.mark.perf


@pytest.fixture
def timer(sessions: sessionmaker[Session]) -> Iterator[QueryTimer]:
    engine = sessions.kw["bind"]
    query_timer = QueryTimer(engine)
    yield query_timer
    query_timer.close()


def _period(dataset: Dataset) -> str:
    return f"from={dataset.first_day.isoformat()}&to={dataset.last_day.isoformat()}"


def test_dataset_has_250_000_linked_journal_calls(dataset: Dataset, sessions: sessionmaker[Session]) -> None:
    with sessions() as session:
        assert session.query(SpendEntry).count() == 250_000
        assert session.query(CallPaper).count() == 250_000
    assert dataset.journal_calls == 250_000


def test_journal_page_for_one_day_loads_within_a_second(
    signed_in: TestClient, dataset: Dataset, timer: QueryTimer
) -> None:
    _measure(
        signed_in,
        f"/journal?from={dataset.last_day.isoformat()}&to={dataset.last_day.isoformat()}",
        timer,
        JOURNAL_PAGE_P95_SECONDS,
        "journal page",
    )


def test_journal_totals_for_twelve_months_load_within_two_seconds(
    signed_in: TestClient, dataset: Dataset, timer: QueryTimer
) -> None:
    start = dataset.last_day - timedelta(days=365)
    _measure(
        signed_in,
        f"/journal?from={start.isoformat()}&to={dataset.last_day.isoformat()}",
        timer,
        JOURNAL_TOTALS_P95_SECONDS,
        "journal totals",
    )


def test_twelve_month_export_completes_while_journal_pages_stay_fast(
    signed_in: TestClient, dataset: Dataset, timer: QueryTimer, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Event()
    original = journal_web._csv_stream

    def streaming(session: Session, journal_filter: JournalFilter) -> Iterator[str]:
        started.set()
        yield from original(session, journal_filter)

    monkeypatch.setattr(journal_web, "_csv_stream", streaming)
    with ThreadPoolExecutor(max_workers=1) as executor:
        export_started = time.perf_counter()
        export = executor.submit(signed_in.get, f"/journal/export?{_period(dataset)}")
        assert started.wait(timeout=JOURNAL_PAGE_P95_SECONDS)
        _measure(
            signed_in,
            f"/journal?from={dataset.last_day.isoformat()}&to={dataset.last_day.isoformat()}",
            timer,
            JOURNAL_PAGE_P95_SECONDS,
            "journal page during export",
        )
        response = export.result(timeout=JOURNAL_EXPORT_SECONDS)

    assert response.status_code == 200
    assert time.perf_counter() - export_started <= JOURNAL_EXPORT_SECONDS
