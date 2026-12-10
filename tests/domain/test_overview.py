"""Tests for the overview filter value object and the time helpers it relies on."""

import ast
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from arxiv_scrubber.domain import overview
from arxiv_scrubber.domain.messages import Message
from arxiv_scrubber.domain.overview import Counter, OverviewFilter
from arxiv_scrubber.i18n import month_bounds, researcher_today

TODAY = date(2026, 12, 9)


def test_empty_fields_mean_all_time_without_category_or_claim() -> None:
    assert OverviewFilter.parse({}, TODAY) == OverviewFilter()
    assert OverviewFilter.parse({"period_start": "", "period_end": " ", "category": "", "claim_id": None}, TODAY) == (
        OverviewFilter()
    )


def test_valid_filter_is_parsed() -> None:
    raw = {"period_start": "2026-01-01", "period_end": "2026-03-31", "category": " cs.LG ", "claim_id": "7"}
    assert OverviewFilter.parse(raw, TODAY) == OverviewFilter(date(2026, 1, 1), date(2026, 3, 31), "cs.LG", 7)


def test_period_ending_today_and_single_day_are_valid() -> None:
    assert OverviewFilter.parse({"period_start": "2026-12-09", "period_end": "2026-12-09"}, TODAY) == OverviewFilter(
        TODAY, TODAY
    )
    assert OverviewFilter.parse({"period_end": "2026-12-09"}, TODAY) == OverviewFilter(None, TODAY)


def test_start_after_end_is_an_error_code() -> None:
    result = OverviewFilter.parse({"period_start": "2026-03-02", "period_end": "2026-03-01"}, TODAY)
    assert result == Message("overview.period_order")


def test_period_in_the_future_is_an_error_code() -> None:
    assert OverviewFilter.parse({"period_start": "2026-12-10", "period_end": "2026-12-20"}, TODAY) == Message(
        "overview.period_future"
    )
    assert OverviewFilter.parse({"period_start": "2026-12-10"}, TODAY) == Message("overview.period_future")
    assert OverviewFilter.parse({"period_end": "2026-12-10"}, TODAY) == Message("overview.period_future")


def test_order_error_wins_when_both_rules_are_broken() -> None:
    result = OverviewFilter.parse({"period_start": "2027-01-02", "period_end": "2027-01-01"}, TODAY)
    assert result == Message("overview.period_order")


@pytest.mark.parametrize(
    "raw",
    [
        {"period_start": "yesterday"},
        {"period_end": "2026-13-40"},
        {"category": "cs.LG; DROP"},
        {"claim_id": "abc"},
        {"claim_id": "-3"},
        {"claim_id": "0"},
        {"claim_id": "٣"},
    ],
)
def test_malformed_fields_fall_back_to_no_limit(raw: dict[str, str]) -> None:
    assert OverviewFilter.parse(raw, TODAY) == OverviewFilter()


def test_counter_keys_cover_every_counter_once() -> None:
    assert len({counter.value for counter in Counter}) == len(Counter) == 14
    assert Counter("related_month") is Counter.RELATED_MONTH


def test_researcher_today_follows_the_time_zone_at_midnight() -> None:
    now = datetime(2026, 12, 9, 23, 30, tzinfo=UTC)
    assert researcher_today("UTC", now) == date(2026, 12, 9)
    assert researcher_today("Pacific/Kiritimati", now) == date(2026, 12, 10)
    assert researcher_today("America/Los_Angeles", now) == date(2026, 12, 9)
    just_after = datetime(2026, 12, 10, 0, 0, tzinfo=UTC)
    assert researcher_today("UTC", just_after) == date(2026, 12, 10)
    assert researcher_today("Pacific/Kiritimati", datetime(2026, 12, 9, 9, 59, tzinfo=UTC)) == date(2026, 12, 9)
    assert researcher_today("Pacific/Kiritimati", datetime(2026, 12, 9, 10, 0, tzinfo=UTC)) == date(2026, 12, 10)


def test_researcher_today_falls_back_to_utc_for_unknown_zone() -> None:
    now = datetime(2026, 12, 9, 23, 30, tzinfo=UTC)
    assert researcher_today("Mars/Olympus", now) == date(2026, 12, 9)


def test_researcher_today_without_now_returns_a_date() -> None:
    assert isinstance(researcher_today("UTC"), date)


def test_filter_in_zone_ahead_of_utc_accepts_its_own_today() -> None:
    now = datetime(2026, 12, 9, 23, 30, tzinfo=UTC)
    raw = {"period_end": "2026-12-10"}
    assert OverviewFilter.parse(raw, researcher_today("UTC", now)) == Message("overview.period_future")
    assert OverviewFilter.parse(raw, researcher_today("Pacific/Kiritimati", now)) == OverviewFilter(
        None, date(2026, 12, 10)
    )


def test_month_bounds() -> None:
    assert month_bounds(date(2026, 12, 9)) == (date(2026, 12, 1), date(2026, 12, 31))
    assert month_bounds(date(2028, 2, 29)) == (date(2028, 2, 1), date(2028, 2, 29))
    assert month_bounds(date(2026, 1, 1)) == (date(2026, 1, 1), date(2026, 1, 31))


def test_domain_module_imports_no_web_or_translation_code() -> None:
    tree = ast.parse(Path(overview.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    forbidden = ("arxiv_scrubber.web", "arxiv_scrubber.i18n", "babel", "jinja2", "fastapi")
    assert not {name for name in imported if name.startswith(forbidden)}
