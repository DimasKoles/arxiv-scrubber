"""Tests for the deterministic embedding fake."""

from __future__ import annotations

from math import sqrt

import pytest

from arxiv_scrubber.adapters.embed import FakeEmbedder


def _similarity(left: list[float], right: list[float]) -> float:
    return sum(left_value * right_value for left_value, right_value in zip(left, right, strict=True))


def test_fake_embedder_is_deterministic_and_l2_normalised() -> None:
    embedder = FakeEmbedder(dim=16)

    first, second = embedder.embed(["quantum photon entanglement", "quantum photon entanglement"])

    assert first == second
    assert sqrt(sum(value * value for value in first)) == pytest.approx(1.0)


def test_fake_embedder_ranks_related_text_above_unrelated_text() -> None:
    embedder = FakeEmbedder()
    query, related, unrelated = embedder.embed(
        [
            "quantum photon entanglement",
            "experiments measure quantum entanglement between photon pairs",
            "genome sequencing studies protein evolution in bacteria",
        ]
    )

    assert _similarity(query, related) > _similarity(query, unrelated)
