from __future__ import annotations

import pytest

from arxiv_scrubber.domain.errors import ProfileInvalid
from arxiv_scrubber.domain.profile import validate_profile


def test_validate_profile_requires_a_category_for_ac_02() -> None:
    with pytest.raises(ProfileInvalid) as caught:
        validate_profile([], [], [])
    assert caught.value.message.code == "profile.category_required"


@pytest.mark.parametrize("category", ["CS.AI", "cs..AI", "cs.ai1", "cs_ai", "cs/"])
def test_validate_profile_rejects_invalid_category_codes(category: str) -> None:
    with pytest.raises(ProfileInvalid) as caught:
        validate_profile([category], [], [])
    assert caught.value.message.code == "profile.category_invalid"


@pytest.mark.parametrize(
    ("topics", "keywords"),
    [([""], []), (["x" * 501], []), ([], [""]), ([], ["x" * 501])],
)
def test_validate_profile_requires_each_topic_and_keyword_to_have_a_valid_length(
    topics: list[str], keywords: list[str]
) -> None:
    with pytest.raises(ProfileInvalid) as caught:
        validate_profile(["cs.AI", "hep-th"], topics, keywords)
    assert caught.value.message.code == "profile.text_length"


def test_validate_profile_accepts_valid_values() -> None:
    validate_profile(["cs.AI", "hep-th"], ["quantum gravity"], ["holography"])


@pytest.mark.parametrize(
    ("methods", "code"),
    [
        ([""], "profile.method_length"),
        (["x" * 201], "profile.method_length"),
        (["Bayesian inference", "  bayesian INFERENCE  "], "profile.method_duplicate"),
    ],
)
def test_validate_profile_rejects_invalid_methods(methods: list[str], code: str) -> None:
    with pytest.raises(ProfileInvalid) as caught:
        validate_profile(["cs.AI"], [], [], methods, [])
    assert caught.value.message.code == code


def test_validate_profile_rejects_invalid_duplicate_or_subscribed_method_categories() -> None:
    with pytest.raises(ProfileInvalid) as caught:
        validate_profile(["cs.AI"], [], [], [], ["cs..AI"])
    assert caught.value.message.code == "profile.method_category_invalid"
    with pytest.raises(ProfileInvalid) as caught:
        validate_profile(["cs.AI"], [], [], [], ["stat.ML", "stat.ML"])
    assert caught.value.message.code == "profile.method_category_duplicate"
    with pytest.raises(ProfileInvalid) as caught:
        validate_profile(["cs.AI"], [], [], [], ["cs.AI"])
    assert caught.value.message.code == "profile.method_category_subscribed"


def test_validate_profile_accepts_methods_and_method_categories() -> None:
    validate_profile(["cs.AI"], ["topic"], ["keyword"], ["Bayesian inference"], ["stat.ML"])
