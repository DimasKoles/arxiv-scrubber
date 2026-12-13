"""Overview read model tests: field and claim series, method groups and the overview card."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_scrubber.adapters.store.models import (
    AIConnection,
    Announcement,
    Job,
    ProfileCategory,
    ProfileMethodCategory,
    ProfileTopic,
    Review,
    RoleBinding,
    Setting,
    SpendEntry,
)
from arxiv_scrubber.domain.overview import OverviewFilter
from arxiv_scrubber.services.overview import (
    EMPTY_CLAIMS,
    EMPTY_FIELD,
    EMPTY_METHODS,
    FORMER_METHOD,
    NAMED_METHOD,
    NOT_RECORDED,
    claim_series,
    field_series,
    method_groups,
    onboarding_state,
    overview_card,
)
from tests.services import test_overview
from tests.services.test_overview import (
    STAMP,
    TODAY,
    _announcement,
    _claim,
    _paper,
    _screening,
    _verdict,
)

session = test_overview.session  # the shared fixture
NOW = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)


def _day(session: Session, day: str) -> int:
    """The announcement of a day, created once (a day and category are unique)."""
    found = session.scalar(select(Announcement.id).where(Announcement.announce_date == day))
    return found if found is not None else _announcement(session, day)


def _subscribe(session: Session, *codes: str) -> None:
    session.add_all(ProfileCategory(category=code, created_at=STAMP) for code in codes)
    session.flush()


def test_paper_in_two_subscribed_categories_counts_in_each_category_and_once_in_the_totals(session: Session) -> None:
    _subscribe(session, "cs.AI", "cs.LG")
    day = _day(session, "2026-03-02")
    both = _paper(session, "2603.0001", categories='["cs.AI","cs.LG","stat.ML"]')
    only = _paper(session, "2603.0002", categories='["cs.AI"]')
    other = _paper(session, "2603.0003", categories='["cs.LG"]')
    _screening(session, both, announcement_id=day, group="direct")
    _screening(session, only, announcement_id=day, group="none")
    _screening(session, other, announcement_id=day, group="other")
    session.commit()

    series = field_series(session)

    assert [(p.day, p.category, p.screened, p.direct, p.other) for p in series.totals] == [
        ("2026-03-02", None, 3, 1, 1)
    ]
    assert [(p.category, p.screened, p.direct, p.other) for p in series.by_category] == [
        ("cs.AI", 2, 1, 0),
        ("cs.LG", 2, 1, 1),
    ]
    assert sum(p.screened for p in series.totals) == 3 < sum(p.screened for p in series.by_category)
    assert [(c.category, c.direct) for c in series.top_categories] == [("cs.AI", 1), ("cs.LG", 1)]


def test_field_series_follows_the_period_and_category_filters(session: Session) -> None:
    _subscribe(session, "cs.AI", "cs.LG")
    for number, (day, categories) in enumerate(
        [("2026-03-02", '["cs.AI"]'), ("2026-03-09", '["cs.AI","cs.LG"]'), ("2026-03-10", '["cs.LG"]')]
    ):
        paper = _paper(session, f"2603.02{number:02d}", categories=categories)
        _screening(session, paper, announcement_id=_day(session, day))
    session.commit()

    by_period = field_series(session, OverviewFilter(period_start=TODAY.replace(day=5)))
    by_category = field_series(session, OverviewFilter(category="cs.LG"))

    assert [p.day for p in by_period.totals] == ["2026-03-09", "2026-03-10"]
    assert [(p.day, p.category) for p in by_category.by_category] == [
        ("2026-03-09", "cs.LG"),
        ("2026-03-10", "cs.LG"),
    ]
    assert sum(p.screened for p in by_category.totals) == 2


def test_series_with_no_matching_papers_report_empty_with_a_reason_and_no_zero_rows(session: Session) -> None:
    nothing = OverviewFilter(category="cs.CV")

    field = field_series(session, nothing)
    claims = claim_series(session, nothing, today=TODAY)
    methods = method_groups(session, nothing, today=TODAY)

    assert (field.totals, field.by_category, field.empty_reason) == ((), (), EMPTY_FIELD)
    assert (claims.claims, claims.empty_reason) == ((), EMPTY_CLAIMS)
    assert (methods.groups, methods.empty_reason) == ((), EMPTY_METHODS)


def test_claim_series_counts_findings_per_claim_and_day_and_lists_the_newest_papers(session: Session) -> None:
    claim = _claim(session, "claim A")
    quiet = _claim(session, "claim B")
    for number, (day, kind) in enumerate(
        [
            ("2026-03-02", "supports"),
            ("2026-03-02", "contradicts"),
            ("2026-03-09", "supports"),
            ("2026-03-10", "extends"),
        ]
    ):
        paper = _paper(session, f"2603.03{number:02d}")
        _screening(session, paper, announcement_id=_day(session, day), status="analysed")
        _verdict(session, paper, claim, kind)
    _verdict(session, _paper(session, "2603.0399"), quiet, "unrelated")
    session.commit()

    trends = {trend.claim: trend for trend in claim_series(session, today=TODAY).claims}

    assert set(trends) == {"claim A"}
    trend = trends["claim A"]
    assert (trend.supports, trend.contradicts, trend.extends) == (2, 1, 1)
    assert [(p.day, p.supports, p.contradicts, p.extends) for p in trend.days] == [
        ("2026-03-02", 1, 1, 0),
        ("2026-03-09", 1, 0, 0),
        ("2026-03-10", 0, 0, 1),
    ]
    assert [p.arxiv_id for p in trend.recent][0] == "2603.0303"
    only_other = claim_series(session, OverviewFilter(claim_id=quiet.id), today=TODAY)
    assert only_other.empty_reason == EMPTY_CLAIMS


def test_method_groups_name_not_recorded_and_former_methods(session: Session) -> None:
    session.add(ProfileTopic(kind="method", text="Kalman filter", created_at=STAMP, updated_at=STAMP))
    for number, (method, group) in enumerate(
        [("kalman  FILTER", "other"), ("Particle filter", "other"), (None, "other"), ("Kalman filter", "direct")]
    ):
        paper = _paper(session, f"2603.04{number:02d}")
        row = _screening(session, paper, announcement_id=_day(session, "2026-03-02"), group=group)
        row.matched_method = method
    session.commit()

    groups = method_groups(session, today=TODAY).groups

    assert [(g.method, g.status, len(g.papers)) for g in groups] == [
        ("Particle filter", FORMER_METHOD, 1),
        ("kalman  FILTER", NAMED_METHOD, 1),
        (None, NOT_RECORDED, 1),
    ]


def test_onboarding_is_finished_when_prerequisites_hold_and_a_review_or_digest_exists(session: Session) -> None:
    state = onboarding_state(session)
    assert not state.finished
    assert state.prerequisites_gap is not None
    assert not state.review_or_digest

    connection = AIConnection(
        kind="api",
        preset="p",
        label="L",
        base_url="http://x",
        api_key="k",
        cost_class="free",
        status="working",
        created_at=STAMP,
    )
    session.add(connection)
    session.flush()
    session.add_all(
        RoleBinding(role=r, connection_id=connection.id, model="m", evaluated=1) for r in ("reading", "judging")
    )
    session.add(ProfileTopic(kind="topic", text="topic", created_at=STAMP, updated_at=STAMP))
    session.commit()
    assert onboarding_state(session).prerequisites_gap is None
    assert not onboarding_state(session).finished

    _day(session, "2026-03-02")  # ready digest
    session.commit()
    assert onboarding_state(session).finished


def test_card_without_data_is_usable_and_lists_the_remaining_steps(session: Session) -> None:
    card = overview_card(session, now=NOW)

    assert not card.onboarding.finished
    assert (card.claims, card.latest_digest, card.newest_related, card.connections) == (0, None, (), ())
    assert card.attention.empty
    assert card.schedule is not None and card.schedule.run_times == ("05:30",)
    assert card.schedule.next_run > NOW


def test_card_summarises_profile_connections_spend_and_what_needs_attention(session: Session) -> None:
    session.add_all(
        [
            ProfileCategory(category="cs.AI", created_at=STAMP),
            ProfileMethodCategory(category="stat.ML", created_at=STAMP),
        ]
    )
    session.add_all(
        [
            ProfileTopic(kind="topic", text="graphs", created_at=STAMP, updated_at=STAMP),
            ProfileTopic(kind="method", text="MCMC", created_at=STAMP, updated_at=STAMP),
        ]
    )
    connection = AIConnection(
        kind="api", preset="p", label="Main", api_key="k", cost_class="priced", status="working", created_at=STAMP
    )
    session.add(connection)
    session.flush()
    session.add(RoleBinding(role="judging", connection_id=connection.id, model="big", evaluated=1))
    for number in range(7):
        paper = _paper(session, f"2603.05{number:02d}")
        _screening(session, paper, announcement_id=_day(session, f"2026-03-0{number + 1}"), group="direct")
    failed = _screening(
        session,
        _paper(session, "2603.0599"),
        announcement_id=_day(session, "2026-03-09"),
        status="analysis_failed",
    )
    assert failed.status == "analysis_failed"
    claim = _claim(session, "no verdict yet")
    session.add(
        Job(
            type="screen",
            payload="{}",
            status="queued",
            attempts=0,
            max_attempts=3,
            next_run_at=STAMP,
            paused_reason="limit_reached",
            created_at=STAMP,
        )
    )
    session.add(
        SpendEntry(
            day="2026-03-15",
            stage="screen",
            model="m",
            cost_class="priced",
            reserved_micros=5,
            actual_micros=3,
            status="settled",
            created_at=STAMP,
        )
    )
    session.add(Review(period_start="2026-01-01", period_end="2026-02-01", status="done", created_at=STAMP))
    session.commit()

    card = overview_card(session, now=NOW)

    assert [c.code for c in card.profile.categories] == ["cs.AI"]
    assert (card.profile.topics, card.profile.methods) == (("graphs",), ("MCMC",))
    assert [c.code for c in card.profile.method_categories] == ["stat.ML"]
    assert [(c.label, [(role.role, role.model, role.status) for role in c.roles]) for c in card.connections] == [
        ("Main", [("judging", "big", "working")])
    ]
    assert (card.spend.priced, card.spend.spent_micros, card.spend.budget_micros) == (True, 3, 1)
    assert card.latest_digest == "2026-03-09"
    assert len(card.newest_related) == 5
    assert [row.day for row in card.newest_related] == sorted((row.day for row in card.newest_related), reverse=True)
    assert card.attention.failed_analyses == 1
    assert card.attention.paused_digest == "limit_reached"
    assert [c.claim_id for c in card.attention.claims_without_verdict] == [claim.id]


def test_card_counts_model_calls_when_no_connection_costs_money(session: Session) -> None:
    session.add(
        AIConnection(
            kind="cli", preset="cli", label="Sub", cost_class="subscription", status="working", created_at=STAMP
        )
    )
    session.add_all(
        SpendEntry(
            day="2026-03-15",
            stage="screen",
            model="m",
            cost_class=cost,
            reserved_micros=0,
            status=status,
            created_at=STAMP,
        )
        for cost, status in (("subscription", "settled"), ("free", "settled"), ("free", "released"))
    )
    session.commit()

    spend = overview_card(session, now=NOW).spend

    assert (spend.priced, spend.calls) == (False, 2)
    assert isinstance(session.get(Setting, 1), Setting)
