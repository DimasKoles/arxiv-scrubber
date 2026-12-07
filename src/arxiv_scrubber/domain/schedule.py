"""Calendar rules for arXiv's US Eastern announcement cycle."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

_EASTERN = ZoneInfo("America/New_York")
_ANNOUNCE_TIME = time(20)
_SUBMISSION_CUTOFF = time(14)


def is_announce_day(value: date) -> bool:
    """Return whether an arXiv listing is dated on a weekday."""
    return value.weekday() < 5


def expected_announce_date(now_utc: datetime) -> date:
    """Return the most recently expected weekday listing date in US Eastern time."""
    local = now_utc.astimezone(_EASTERN)
    local_time = local.timetz().replace(tzinfo=None)
    if local.weekday() < 4:
        if local_time >= _ANNOUNCE_TIME:
            return local.date() + timedelta(days=1)
        return local.date()
    if local.weekday() == 4:
        return local.date()
    if local.weekday() == 5:
        return local.date() - timedelta(days=1)
    if local_time >= _ANNOUNCE_TIME:
        return local.date() + timedelta(days=1)
    return local.date() - timedelta(days=2)


def scheduled_announce_at(announce_date: date) -> datetime:
    """Return the UTC instant when the listing for ``announce_date`` is expected."""
    if not is_announce_day(announce_date):
        raise ValueError("announcement dates must be weekdays")
    local = datetime.combine(announce_date - timedelta(days=1), _ANNOUNCE_TIME, tzinfo=_EASTERN)
    return local.astimezone(UTC)


def previous_announce_date(announce_date: date) -> date:
    """Return the weekday before an announcement date."""
    previous = announce_date - timedelta(days=1)
    while not is_announce_day(previous):
        previous -= timedelta(days=1)
    return previous


def submission_window(announce_date: date) -> tuple[datetime, datetime]:
    """Return the Eastern submission-cutoff window for one announced date."""
    end_date = previous_announce_date(announce_date)
    start = datetime.combine(previous_announce_date(end_date), _SUBMISSION_CUTOFF, tzinfo=_EASTERN)
    end = datetime.combine(end_date, _SUBMISSION_CUTOFF, tzinfo=_EASTERN)
    return start.astimezone(UTC), end.astimezone(UTC)
