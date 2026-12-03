"""Tests for the publication times displayed on the run schedule page."""

from __future__ import annotations

from datetime import UTC, date, datetime

from arxiv_scrubber.domain.arxiv_calendar import publication_times


def test_publication_times_convert_from_eastern_across_the_kyiv_dst_change() -> None:
    before_kyiv_changes = publication_times(date(2026, 3, 8), "Europe/Kyiv")
    after_kyiv_changes = publication_times(date(2026, 3, 29), "Europe/Kyiv")

    assert before_kyiv_changes.announced_at == datetime(
        2026, 3, 9, 2, 0, tzinfo=before_kyiv_changes.announced_at.tzinfo
    )
    assert before_kyiv_changes.feed_refresh_at == datetime(
        2026, 3, 9, 6, 0, tzinfo=before_kyiv_changes.feed_refresh_at.tzinfo
    )
    assert after_kyiv_changes.announced_at == datetime(2026, 3, 30, 3, 0, tzinfo=after_kyiv_changes.announced_at.tzinfo)
    assert after_kyiv_changes.feed_refresh_at == datetime(
        2026, 3, 30, 7, 0, tzinfo=after_kyiv_changes.feed_refresh_at.tzinfo
    )


def test_publication_times_follow_us_eastern_daylight_saving_in_utc() -> None:
    winter = publication_times(date(2026, 3, 1), "UTC")
    summer = publication_times(date(2026, 3, 8), "UTC")

    assert winter.announced_at == datetime(2026, 3, 2, 1, 0, tzinfo=UTC)
    assert winter.feed_refresh_at == datetime(2026, 3, 2, 5, 0, tzinfo=UTC)
    assert summer.announced_at == datetime(2026, 3, 9, 0, 0, tzinfo=UTC)
    assert summer.feed_refresh_at == datetime(2026, 3, 9, 4, 0, tzinfo=UTC)
