"""Tests for journal rows, filters and totals."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_scrubber.adapters.store.db import make_engine, session_factory
from arxiv_scrubber.adapters.store.migrate import DATABASE_FILENAME, run_migrations
from arxiv_scrubber.adapters.store.models import (
    Action,
    AIConnection,
    CallPaper,
    Paper,
    PaperVersion,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.config import AppConfig
from arxiv_scrubber.domain.errors import JournalInvalid
from arxiv_scrubber.services.journal import (
    PAGE_SIZE,
    CostSource,
    JournalFilter,
    check_period,
    format_amount,
    format_row,
    journal_page,
    journal_totals,
)

DAY = date(2026, 1, 10)
FILTER = JournalFilter(DAY, DAY)


def _sessions(tmp_path: Path, time_zone: str = "UTC") -> sessionmaker[Session]:
    run_migrations(AppConfig(data_dir=tmp_path))
    sessions = session_factory(make_engine(tmp_path / DATABASE_FILENAME))
    with sessions.begin() as session:
        session.add(
            Setting(
                id=1,
                daily_budget_micros=10_000_000,
                top_n=40,
                analysis_threshold=70,
                embedding_model="embed",
                profile_revision=0,
                updated_at="2026-01-01T00:00:00Z",
                time_zone=time_zone,
            )
        )
        session.add_all(
            [
                Action(id=1, kind="digest_run", trigger="schedule", started_at="2026-01-10T05:00:00Z"),
                Action(id=2, kind="analyse_now", trigger="button", started_at="2026-01-10T06:00:00Z"),
                AIConnection(
                    id=1,
                    kind="api",
                    preset="compatible",
                    label="Free",
                    cost_class="free",
                    status="working",
                    created_at="n",
                ),
                AIConnection(
                    id=2,
                    kind="api",
                    preset="compatible",
                    label="Paid",
                    cost_class="priced",
                    status="working",
                    created_at="n",
                ),
            ]
        )
    return sessions


def _entry(session: Session, entry_id: int, **values: object) -> SpendEntry:
    fields: dict[str, object] = {
        "id": entry_id,
        "day": "2026-01-10",
        "stage": "judge",
        "model": "model-x",
        "action_id": 1,
        "connection_id": 2,
        "cost_class": "priced",
        "cost_source": "reported",
        "reserved_micros": 5_000,
        "actual_micros": 4_000,
        "input_tokens": 100,
        "output_tokens": 10,
        "status": "settled",
        "created_at": f"2026-01-10T05:{entry_id % 60:02d}:00Z",
    }
    fields.update(values)
    entry = SpendEntry(**fields)
    session.add(entry)
    return entry


def _sources(session: Session, journal_filter: JournalFilter = FILTER) -> dict[int, CostSource]:
    return {row.id: row.cost_source for row in journal_page(session, journal_filter).rows}


def test_every_cost_source_is_classified_from_the_call_own_outcome(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _entry(session, 1)
        _entry(session, 2, cost_source="estimate", actual_micros=5_000)
        _entry(session, 3, cost_source=None)
        _entry(session, 4, cost_class="free", connection_id=1, cost_source=None, actual_micros=0, reserved_micros=0)
        _entry(session, 5, cost_class="subscription", cost_source=None, actual_micros=0, reserved_micros=0)
        _entry(session, 6, connection_id=1)
        _entry(session, 7, status="released", outcome="interrupted", actual_micros=None, cost_source=None)
        _entry(session, 8, status="released", outcome="provider_error", actual_micros=None, cost_source=None)
        _entry(session, 9, status="reserved", actual_micros=None, cost_source=None)
    with sessions() as session:
        assert _sources(session) == {
            1: CostSource.REPORTED,
            2: CostSource.ESTIMATE,
            3: CostSource.UNSOURCED,
            4: CostSource.COUNTED_NOT_PRICED,
            5: CostSource.COUNTED_NOT_PRICED,
            6: CostSource.BILLED_ON_FREE_CONNECTION,
            7: CostSource.INTERRUPTED,
            8: CostSource.NOT_BILLED,
            9: CostSource.NOT_SETTLED,
        }


def test_amounts_follow_the_source_and_small_ones_keep_their_decimals(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _entry(session, 1, actual_micros=1_230_000)
        _entry(session, 2, actual_micros=4_000)
        _entry(session, 3, actual_micros=3)
        _entry(session, 4, cost_class="free", connection_id=1, actual_micros=0, reserved_micros=0)
        _entry(session, 5, status="released", outcome="interrupted", actual_micros=None, reserved_micros=7_000)
    with sessions() as session:
        rows = {row.id: row for row in journal_page(session, FILTER).rows}
        zone = ZoneInfo("UTC")
        shown = {entry_id: format_row(row, zone).amount for entry_id, row in rows.items()}
    assert shown == {1: "1.23", 2: "0.0040", 3: "0.000003", 4: None, 5: "0.0070"}
    assert format_amount(0) == "0.0000"
    assert format_amount(10_000) == "0.01"
    assert format_amount(9_999) == "0.0100"


def test_row_time_is_shown_in_the_schedule_zone_with_the_zone_named(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path, "Europe/Berlin")
    with sessions.begin() as session:
        _entry(session, 1, created_at="2026-01-10T23:30:00Z")
    with sessions() as session:
        row = journal_page(session, JournalFilter(date(2026, 1, 11), date(2026, 1, 11))).rows[0]
        assert format_row(row, ZoneInfo("Europe/Berlin")).time == "2026-01-11 00:30:00 CET"
        assert journal_page(session, FILTER).rows == []


def test_totals_keep_money_apart_from_quota_and_equal_the_ledger(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _entry(session, 1)
        _entry(session, 2, action_id=2, actual_micros=6_000, model="model-y")
        _entry(session, 3, connection_id=1, actual_micros=1_000)
        _entry(session, 4, cost_class="free", connection_id=1, actual_micros=0, reserved_micros=0, input_tokens=40)
        _entry(session, 5, cost_class="subscription", actual_micros=0, reserved_micros=0, output_tokens=7)
        _entry(session, 6, status="released", outcome="interrupted", actual_micros=None, reserved_micros=9_000)
        _entry(session, 7, status="reserved", actual_micros=None, reserved_micros=8_000)
    with sessions() as session:
        ledger = session.scalar(
            select(func.sum(SpendEntry.actual_micros)).where(
                SpendEntry.status == "settled", SpendEntry.cost_class == "priced"
            )
        )
        totals = journal_totals(session, FILTER)
    assert totals.total.money_micros == ledger == 11_000
    assert (totals.total.money_calls, totals.total.quota_calls) == (3, 2)
    assert (totals.total.quota_input_tokens, totals.total.quota_output_tokens) == (140, 17)
    assert totals.total.calls == 7
    assert totals.by_action["digest_run"].money_micros == 5_000
    assert totals.by_action["analyse_now"].money_micros == 6_000
    assert totals.by_model["model-y"].money_micros == 6_000
    assert totals.by_day["2026-01-10"].money_micros == 11_000
    assert sum(group.money_micros for group in totals.by_action.values()) == ledger


def test_legacy_rows_form_their_own_group_by_original_stage(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        _entry(session, 1)
        _entry(session, 2, action_id=None, stage="extract", cost_source=None, actual_micros=2_000)
        _entry(session, 3, action_id=None, stage="extract", cost_source=None, actual_micros=3_000)
        _entry(session, 4, action_id=None, stage="judge", cost_class="free", actual_micros=0, reserved_micros=0)
    with sessions() as session:
        totals = journal_totals(session, FILTER)
        shown = {row.id for row in journal_page(session, FILTER).rows}
        legacy = journal_page(session, JournalFilter(DAY, DAY, legacy=True)).rows
    assert shown == {1}
    assert {row.id for row in legacy} == {2, 3, 4}
    assert {row.action_kind for row in legacy} == {None}
    assert set(totals.by_action) == {"digest_run"}
    assert totals.by_action["digest_run"].money_micros == 4_000
    assert totals.legacy_by_stage["extract"].money_micros == 5_000
    assert totals.legacy_by_stage["extract"].calls == 2
    assert totals.legacy_by_stage["judge"].quota_calls == 1
    assert totals.total.money_micros == 9_000


def test_filters_narrow_rows_and_totals(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        session.add_all(
            [
                Paper(
                    id=1,
                    arxiv_id="2401.00001",
                    latest_version=2,
                    title="First",
                    abstract="a",
                    authors="[]",
                    categories="[]",
                    created_at="n",
                    updated_at="n",
                ),
                PaperVersion(id=11, paper_id=1, version=1, created_at="n"),
                PaperVersion(id=12, paper_id=1, version=2, created_at="n"),
            ]
        )
        session.flush()
        _entry(session, 1, outcome="ok")
        _entry(session, 2, action_id=2, model="model-y", connection_id=1, outcome="provider_error")
        _entry(session, 3)
        session.flush()
        session.add_all(
            [CallPaper(spend_entry_id=1, paper_version_id=11), CallPaper(spend_entry_id=1, paper_version_id=12)]
        )
        session.add(CallPaper(spend_entry_id=3, paper_version_id=12))

    def ids(**values: object) -> set[int]:
        with sessions() as session:
            return {row.id for row in journal_page(session, JournalFilter(DAY, DAY, **values)).rows}  # type: ignore[arg-type]

    assert ids(action_kind="analyse_now") == {2}
    assert ids(action_id=1) == {1, 3}
    assert ids(model="model-y") == {2}
    assert ids(connection_id=1) == {2}
    assert ids(outcome="ok") == {1}
    assert ids(paper_id=1) == {1, 3}
    assert ids(paper_id=2) == set()
    with sessions() as session:
        rows = {row.id: row for row in journal_page(session, JournalFilter(DAY, DAY, paper_id=1)).rows}
        assert [paper.arxiv_id for paper in rows[1].papers] == ["2401.00001"]
        assert journal_totals(session, JournalFilter(DAY, DAY, model="model-y")).total.calls == 1


def test_pages_are_keyset_ordered_newest_first(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    with sessions.begin() as session:
        for entry_id in range(1, PAGE_SIZE + 6):
            _entry(session, entry_id, created_at="2026-01-10T05:00:00Z" if entry_id % 2 else "2026-01-10T06:00:00Z")
    with sessions() as session:
        first = journal_page(session, FILTER)
        assert len(first.rows) == PAGE_SIZE
        assert first.next_after is not None
        second = journal_page(session, FILTER, first.next_after)
        assert second.next_after is None
        seen = [row.id for row in first.rows + second.rows]
        keys = [(row.created_at, row.id) for row in first.rows + second.rows]
    assert sorted(seen) == list(range(1, PAGE_SIZE + 6))
    assert keys == sorted(keys, reverse=True)


def test_period_is_validated() -> None:
    today = date(2026, 1, 10)
    check_period(date(2026, 1, 1), today, today)
    check_period(today, today, today)
    with pytest.raises(JournalInvalid) as order:
        check_period(date(2026, 1, 5), date(2026, 1, 4), today)
    assert order.value.message.code == "journal.period_order"
    with pytest.raises(JournalInvalid) as future:
        check_period(date(2026, 1, 11), date(2026, 1, 12), today)
    assert future.value.message.code == "journal.period_future"
    # A period that ends in the future but already started is still shown.
    check_period(today, date(2026, 1, 12), today)
