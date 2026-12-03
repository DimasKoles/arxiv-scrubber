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


def place(relation: Relation, topic: int, method: int) -> Group:
    """Place a judgement according to its relation label and threshold scores."""
    if relation is Relation.SAME_PROBLEM and topic >= DIRECT_TOPIC_MIN:
        return Group.DIRECT
    if relation is Relation.STUDIES_METHOD and method >= OTHER_METHOD_MIN:
        return Group.OTHER
    return Group.NONE


def order_key(topic: int, method: int) -> tuple[int, int]:
    """Sort visible papers by their strongest score, then topic score, descending."""
    return (-max(topic, method), -topic)


def needs_analysis(group: Group) -> bool:
    """Return whether a placed paper is eligible for deep analysis."""
    return group in (Group.DIRECT, Group.OTHER)
