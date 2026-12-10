"""Timing guard for the overview and the analytics on a generated one-year dataset (AC-03, AC-06; SAD §10)."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from datetime import timedelta
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, event
from sqlalchemy.engine.interfaces import ExecutionContext
from sqlalchemy.orm import Session, sessionmaker

from .dataset import Dataset

LOADS = 20
ROUNDS = 3
OVERVIEW_P95_SECONDS = 1.0
ANALYTICS_P95_SECONDS = 2.0

pytestmark = pytest.mark.perf


class QueryTimer:
    """Remembers the slowest statement seen on an engine, so a failure can name it."""

    def __init__(self, engine: Engine) -> None:
        self.slowest = (0.0, "")
        self._engine = engine
        event.listen(engine, "before_cursor_execute", self._start)
        event.listen(engine, "after_cursor_execute", self._stop)

    def close(self) -> None:
        event.remove(self._engine, "before_cursor_execute", self._start)
        event.remove(self._engine, "after_cursor_execute", self._stop)

    def _start(
        self, conn: object, cursor: object, statement: str, parameters: object, context: ExecutionContext, many: bool
    ) -> None:
        context._query_started = time.perf_counter()  # type: ignore[attr-defined]

    def _stop(
        self, conn: object, cursor: object, statement: str, parameters: object, context: ExecutionContext, many: bool
    ) -> None:
        elapsed = time.perf_counter() - context._query_started  # type: ignore[attr-defined]
        if elapsed > self.slowest[0]:
            self.slowest = (elapsed, " ".join(statement.split())[:400])


@pytest.fixture
def timer(sessions: sessionmaker[Session]) -> Iterator[QueryTimer]:
    engine = sessions.kw["bind"]
    query_timer = QueryTimer(engine)
    yield query_timer
    query_timer.close()


def _p95(samples: list[float]) -> float:
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1]


def _measure_round(client: TestClient, url: str, timer: QueryTimer) -> tuple[float, tuple[float, str]]:
    assert client.get(url).status_code == 200  # warm-up: first load opens the connection and the template cache
    timer.slowest = (0.0, "")
    samples: list[float] = []
    for _ in range(LOADS):
        started = time.perf_counter()
        response = client.get(url)
        samples.append(time.perf_counter() - started)
        assert response.status_code == 200
    return _p95(samples), timer.slowest


def _measure(client: TestClient, url: str, timer: QueryTimer, limit: float, label: str) -> None:
    rounds: list[tuple[float, tuple[float, str]]] = []
    for _ in range(ROUNDS):
        result = _measure_round(client, url, timer)
        rounds.append(result)
        if result[0] <= limit:
            return

    best_p95, (seconds, statement) = min(rounds, key=lambda result: result[0])
    round_p95s = "; ".join(f"round {number} p95 {p95:.2f}s" for number, (p95, _) in enumerate(rounds, start=1))
    pytest.fail(
        f"{label}: {round_p95s}; best p95 {best_p95:.2f}s exceeds {limit:.0f}s; "
        f"slowest query {seconds:.2f}s: {statement}"
    )


def test_dataset_is_one_year_of_screenings(dataset: Dataset) -> None:
    assert dataset.screenings >= 100_000
    assert (dataset.last_day - dataset.first_day).days <= 366


def test_overview_card_loads_within_a_second(signed_in: TestClient, dataset: Dataset, timer: QueryTimer) -> None:
    _measure(signed_in, "/overview", timer, OVERVIEW_P95_SECONDS, "overview")


def test_analytics_loads_within_two_seconds_with_any_filter(
    signed_in: TestClient, dataset: Dataset, timer: QueryTimer
) -> None:
    filters = {
        "period": {
            "period_start": (dataset.last_day - timedelta(days=90)).isoformat(),
            "period_end": dataset.last_day.isoformat(),
        },
        "category": {"category": "astro-ph.CO"},
        "claim": {"claim_id": str(dataset.claim_ids[0])},
    }
    for label, values in filters.items():
        _measure(signed_in, f"/analytics/body?{urlencode(values)}", timer, ANALYTICS_P95_SECONDS, f"analytics {label}")


class _Response:
    status_code = 200


class _Client:
    def __init__(self, timer: QueryTimer) -> None:
        self.calls = 0
        self._timer = timer

    def get(self, url: str) -> _Response:
        self.calls += 1
        self._timer.slowest = (0.4, "SELECT slow_statement")
        return _Response()


def _clock_values(durations: list[float]) -> Iterator[float]:
    current = 0.0
    for duration in durations:
        yield current
        current += duration
        yield current


def test_measure_passes_when_a_later_round_meets_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    timer = QueryTimer.__new__(QueryTimer)
    client = _Client(timer)
    clock = _clock_values([0.2] * LOADS + [0.05] * LOADS)
    monkeypatch.setattr(time, "perf_counter", lambda: next(clock))

    _measure(client, "/overview", timer, 0.1, "overview")

    assert client.calls == 2 * (LOADS + 1)


def test_measure_reports_all_rounds_and_best_round_query(monkeypatch: pytest.MonkeyPatch) -> None:
    timer = QueryTimer.__new__(QueryTimer)
    client = _Client(timer)
    clock = _clock_values([0.3] * LOADS + [0.2] * LOADS + [0.25] * LOADS)
    monkeypatch.setattr(time, "perf_counter", lambda: next(clock))

    with pytest.raises(pytest.fail.Exception) as error:
        _measure(client, "/overview", timer, 0.1, "overview")

    message = str(error.value)
    assert "round 1 p95 0.30s" in message
    assert "round 2 p95 0.20s" in message
    assert "round 3 p95 0.25s" in message
    assert "slowest query 0.40s: SELECT slow_statement" in message
