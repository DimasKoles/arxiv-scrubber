"""Free embedding-based ranking: similarity, feedback adjustment, shown relevance."""

from __future__ import annotations

import math
from collections.abc import Sequence

FEEDBACK_WEIGHT = 0.15
FEEDBACK_WINDOW_DAYS = 180
_SHOWN_FLOOR = 0.2
_SHOWN_SPAN = 0.6


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity of two vectors; zero when either has no magnitude."""
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    if norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / norm


def max_cosine(vector: Sequence[float], others: Sequence[Sequence[float]]) -> float:
    """Highest cosine to any of ``others``; zero when there are none."""
    return max((cosine(vector, other) for other in others), default=0.0)


def feedback_adjustment(
    vector: Sequence[float], relevant: Sequence[Sequence[float]], not_relevant: Sequence[Sequence[float]]
) -> float:
    """Move similarity up near papers marked relevant and down near papers marked not relevant."""
    return FEEDBACK_WEIGHT * max_cosine(vector, relevant) - FEEDBACK_WEIGHT * max_cosine(vector, not_relevant)


def rank_similarity(
    vector: Sequence[float],
    profile: Sequence[Sequence[float]],
    relevant: Sequence[Sequence[float]],
    not_relevant: Sequence[Sequence[float]],
) -> float:
    """Similarity to the profile including the feedback adjustment."""
    return max_cosine(vector, profile) + feedback_adjustment(vector, relevant, not_relevant)


def shown_relevance(similarity: float) -> int:
    """Map a similarity to the 0-100 score shown for papers without a paid score."""
    return round(100 * min(max((similarity - _SHOWN_FLOOR) / _SHOWN_SPAN, 0.0), 1.0))
