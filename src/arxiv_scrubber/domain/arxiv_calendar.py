"""arXiv publication instants for the run schedule."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

_EASTERN = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class PublicationTimes:
    """The local instants for one arXiv announcement evening and its feed refresh."""

    announced_at: datetime
    feed_refresh_at: datetime


def expected_publication_at(announce_date: date) -> datetime:
    """Return the UTC instant of midnight US Eastern at the start of ``announce_date``."""
    return datetime.combine(announce_date, time(0), tzinfo=_EASTERN).astimezone(UTC)


def publication_times(announce_evening: date, time_zone: str) -> PublicationTimes:
    """Convert arXiv's US Eastern announcement evening and feed refresh into ``time_zone``."""
    zone = ZoneInfo(time_zone)
    announced_at = datetime.combine(announce_evening, time(20), tzinfo=_EASTERN)
    feed_refresh_at = datetime.combine(announce_evening + timedelta(days=1), time(0), tzinfo=_EASTERN)
    return PublicationTimes(
        announced_at=announced_at.astimezone(zone),
        feed_refresh_at=feed_refresh_at.astimezone(zone),
    )
