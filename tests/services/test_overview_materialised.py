"""The materialised base of one request changes nothing a reader sees and leaves nothing behind (ADR-0031)."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.orm import Session

from arxiv_scrubber.domain.overview import Counter, OverviewFilter
from arxiv_scrubber.services.overview import (
    claim_series,
    counters,
    field_series,
    materialised,
    method_groups,
    papers_behind,
)
from tests.services import test_overview
from tests.services.test_overview import TODAY, _claim, _paper, _screening, _verdict
from tests.services.test_overview_series import _day, _subscribe

session = test_overview.session  # the shared fixture


def _seed(session: Session) -> None:
    _subscribe(session, "cs.AI", "cs.LG")
    claim = _claim(session, "claim A")
    for number, (day, kind, group, categories) in enumerate(
        [
            ("2026-03-02", "supports", "direct", '["cs.AI"]'),
            ("2026-03-09", "contradicts", "direct", '["cs.AI","cs.LG"]'),
            ("2026-03-10", "unclear", "other", '["cs.LG"]'),
        ]
    ):
        paper = _paper(session, f"2603.05{number:02d}", categories=categories)
        _screening(session, paper, announcement_id=_day(session, day), group=group, status="analysed")
        _verdict(session, paper, claim, kind)
    session.commit()


def _temp_tables(session: Session) -> list[str]:
    return list(session.scalars(text("SELECT name FROM sqlite_temp_master WHERE type = 'table'")))


def _temp_columns(session: Session) -> list[str]:
    return list(session.scalars(text("SELECT name FROM pragma_table_info('overview_base') ORDER BY cid")))


def test_reads_inside_the_block_equal_reads_outside_and_the_copy_is_dropped(session: Session) -> None:
    _seed(session)
    for filters in (OverviewFilter(), OverviewFilter(category="cs.LG")):
        plain = (
            counters(session, today=TODAY, filters=filters),
            field_series(session, filters),
            claim_series(session, filters, today=TODAY),
            method_groups(session, filters, today=TODAY),
        )
        with materialised(session, filters):
            assert _temp_tables(session) == ["overview_base"]
            assert _temp_columns(session) == [
                "screening_id",
                "paper_id",
                "day",
                "version",
                "score",
                "topic_score",
                "method_score",
                "grp",
                "matched_method",
                "analysed",
            ]
            shared = (
                counters(session, today=TODAY, filters=filters),
                field_series(session, filters),
                claim_series(session, filters, today=TODAY),
                method_groups(session, filters, today=TODAY),
            )
        assert shared == plain
        assert _temp_tables(session) == []


def test_reads_under_other_filters_inside_the_block_use_their_own_rows(session: Session) -> None:
    _seed(session)
    other = OverviewFilter(category="cs.LG")
    expected = counters(session, today=TODAY, filters=other)

    with materialised(session):
        assert counters(session, today=TODAY, filters=other) == expected


def test_materialised_rows_keep_the_earliest_announcement_day(session: Session) -> None:
    paper = _paper(session, "2603.0999", versions=2)
    _screening(session, paper, version=1, announcement_id=_day(session, "2026-03-02"))
    _screening(session, paper, version=2, announcement_id=_day(session, "2026-03-05"))
    session.commit()

    with materialised(session):
        row = papers_behind(session, Counter.RELATED_ALL, today=TODAY)[0]

    assert (row.version, row.day) == (2, "2026-03-02")
