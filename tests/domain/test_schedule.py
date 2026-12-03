"""Tests for the arXiv announcement calendar."""

from datetime import UTC, date, datetime

from arxiv_scrubber.domain.schedule import expected_announce_date, is_announce_day, scheduled_announce_at


def test_announcement_days_are_weekdays() -> None:
    assert is_announce_day(date(2026, 1, 2))
    assert not is_announce_day(date(2026, 1, 3))


def test_expected_date_switches_at_sunday_evening_across_dst() -> None:
    assert expected_announce_date(datetime(2026, 3, 8, 23, 59, tzinfo=UTC)) == date(2026, 3, 6)
    assert expected_announce_date(datetime(2026, 3, 9, 0, 0, tzinfo=UTC)) == date(2026, 3, 9)
    assert expected_announce_date(datetime(2026, 11, 2, 0, 59, tzinfo=UTC)) == date(2026, 10, 30)
    assert expected_announce_date(datetime(2026, 11, 2, 1, 0, tzinfo=UTC)) == date(2026, 11, 2)


def test_expected_date_moves_to_the_next_listing_after_a_weekday_announcement() -> None:
    assert expected_announce_date(datetime(2026, 3, 11, 23, 59, tzinfo=UTC)) == date(2026, 3, 11)
    assert expected_announce_date(datetime(2026, 3, 12, 0, 0, tzinfo=UTC)) == date(2026, 3, 12)


def test_scheduled_announce_at_uses_eastern_offset_across_dst() -> None:
    assert scheduled_announce_at(date(2026, 3, 9)) == datetime(2026, 3, 9, 0, 0, tzinfo=UTC)
    assert scheduled_announce_at(date(2026, 11, 2)) == datetime(2026, 11, 2, 1, 0, tzinfo=UTC)
