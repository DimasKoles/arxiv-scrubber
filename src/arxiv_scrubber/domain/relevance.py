"""Pure rules for placing two-axis relevance judgements into review groups."""

from __future__ import annotations

from enum import StrEnum

DIRECT_TOPIC_MIN = 60
OTHER_METHOD_MIN = 70


class Relation(StrEnum):
    """The fixed relation labels a judgement may report."""

    SAME_PROBLEM = "same_problem"
    STUDIES_METHOD = "studies_method"
    APPLIES_METHOD_ELSEWHERE = "applies_method_elsewhere"
    NEIGHBOURING_TOPIC = "neighbouring_topic"
    UNRELATED = "unrelated"


class Group(StrEnum):
    """The presentation group selected by the owner's relevance policy."""

    DIRECT = "direct"
    OTHER = "other"
    NONE = "none"


class BelowThresholdReason(StrEnum):
    """Why a judged paper did not enter a visible relevance group."""

    TOPIC_SCORE_BELOW_THRESHOLD = "topic_score_below_threshold"
    METHOD_SCORE_BELOW_THRESHOLD = "method_score_below_threshold"
    METHOD_APPLIED_ELSEWHERE = "method_applied_elsewhere"
    NEIGHBOURING_TOPIC = "neighbouring_topic"
    UNRELATED = "unrelated"
    METHOD_CATEGORY_ONLY = "method_category_only"


def place(relation: Relation, topic: int, method: int) -> Group:
    """Place a judgement according to its relation label and threshold scores."""
    if relation is Relation.SAME_PROBLEM and topic >= DIRECT_TOPIC_MIN:
        return Group.DIRECT
    if relation is Relation.STUDIES_METHOD and method >= OTHER_METHOD_MIN:
        return Group.OTHER
    return Group.NONE


def below_threshold_reason(
    relation: Relation, topic: int, method: int, *, method_category: bool = False
) -> BelowThresholdReason | None:
    """Return the rule that keeps a judged paper below the profile threshold."""
    if method_category and relation is not Relation.STUDIES_METHOD:
        return BelowThresholdReason.METHOD_CATEGORY_ONLY
    if relation is Relation.SAME_PROBLEM and topic < DIRECT_TOPIC_MIN:
        return BelowThresholdReason.TOPIC_SCORE_BELOW_THRESHOLD
    if relation is Relation.STUDIES_METHOD and method < OTHER_METHOD_MIN:
        return BelowThresholdReason.METHOD_SCORE_BELOW_THRESHOLD
    return {
        Relation.APPLIES_METHOD_ELSEWHERE: BelowThresholdReason.METHOD_APPLIED_ELSEWHERE,
        Relation.NEIGHBOURING_TOPIC: BelowThresholdReason.NEIGHBOURING_TOPIC,
        Relation.UNRELATED: BelowThresholdReason.UNRELATED,
    }.get(relation)


def order_key(topic: int, method: int) -> tuple[int, int]:
    """Sort visible papers by their strongest score, then topic score, descending."""
    return (-max(topic, method), -topic)


def needs_analysis(group: Group) -> bool:
    """Return whether a placed paper is eligible for deep analysis."""
    return group in (Group.DIRECT, Group.OTHER)
