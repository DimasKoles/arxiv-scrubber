from __future__ import annotations

import pytest

from arxiv_scrubber.domain.relevance import (
    BelowThresholdReason,
    Group,
    Relation,
    below_threshold_reason,
    needs_analysis,
    order_key,
    place,
)


@pytest.mark.parametrize(
    ("relation", "topic", "method", "expected"),
    [
        (Relation.SAME_PROBLEM, 60, 0, Group.DIRECT),
        (Relation.STUDIES_METHOD, 0, 70, Group.OTHER),
        (Relation.APPLIES_METHOD_ELSEWHERE, 0, 100, Group.NONE),
    ],
)
def test_place_covers_the_ac_10_examples(relation: Relation, topic: int, method: int, expected: Group) -> None:
    assert place(relation, topic, method) is expected


def test_place_requires_the_matching_relation_and_threshold() -> None:
    assert place(Relation.SAME_PROBLEM, 59, 100) is Group.NONE
    assert place(Relation.STUDIES_METHOD, 100, 69) is Group.NONE


@pytest.mark.parametrize(
    ("relation", "topic", "method", "method_category", "expected"),
    [
        (Relation.SAME_PROBLEM, 59, 100, False, BelowThresholdReason.TOPIC_SCORE_BELOW_THRESHOLD),
        (Relation.STUDIES_METHOD, 100, 69, False, BelowThresholdReason.METHOD_SCORE_BELOW_THRESHOLD),
        (Relation.APPLIES_METHOD_ELSEWHERE, 100, 100, False, BelowThresholdReason.METHOD_APPLIED_ELSEWHERE),
        (Relation.NEIGHBOURING_TOPIC, 100, 100, False, BelowThresholdReason.NEIGHBOURING_TOPIC),
        (Relation.UNRELATED, 100, 100, False, BelowThresholdReason.UNRELATED),
        (Relation.SAME_PROBLEM, 90, 100, True, BelowThresholdReason.METHOD_CATEGORY_ONLY),
    ],
)
def test_below_threshold_reason_explains_every_relation_and_rule(
    relation: Relation, topic: int, method: int, method_category: bool, expected: BelowThresholdReason
) -> None:
    assert below_threshold_reason(relation, topic, method, method_category=method_category) is expected


def test_order_key_sorts_by_the_highest_score_then_topic_score() -> None:
    scores = [(60, 90), (80, 90), (90, 80), (70, 70)]

    assert sorted(scores, key=lambda score: order_key(*score)) == [(90, 80), (80, 90), (60, 90), (70, 70)]


@pytest.mark.parametrize(
    ("group", "expected"),
    [(Group.DIRECT, True), (Group.OTHER, True), (Group.NONE, False)],
)
def test_needs_analysis_for_visible_groups_only(group: Group, expected: bool) -> None:
    assert needs_analysis(group) is expected
