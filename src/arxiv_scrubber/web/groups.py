"""Group placement and ordering of screened papers on digest and search pages."""

from __future__ import annotations

from typing import Protocol

from arxiv_scrubber.domain.relevance import Group, order_key

EARLIER = "earlier"
_RANK = {Group.DIRECT.value: 0, Group.OTHER.value: 1, EARLIER: 2, Group.NONE.value: 3}


class Placed(Protocol):
    """The fields of a page entry that decide its group and its place inside it."""

    @property
    def group(self) -> str: ...
    @property
    def topic_score(self) -> int | None: ...
    @property
    def method_score(self) -> int | None: ...
    @property
    def screening_id(self) -> int: ...


def group_of(grp: str | None) -> str:
    """Rows without a group (ranked only, or stored before two-axis judging) belong to Not relevant."""
    return grp if grp in (Group.DIRECT.value, Group.OTHER.value) else Group.NONE.value


def arrange[E: Placed](entries: list[E]) -> list[E]:
    """Stable-sort entries into Directly related, Related otherwise, then the rest in their given order.

    Earlier scoring and Not relevant rows keep the order they came in."""

    def key(entry: E) -> tuple[int, int, int, int]:
        if entry.group in (EARLIER, Group.NONE.value):
            return (_RANK[entry.group], 0, 0, 0)
        strongest, topic = order_key(entry.topic_score or 0, entry.method_score or 0)
        return (_RANK[entry.group], strongest, topic, -entry.screening_id)

    return sorted(entries, key=key)
