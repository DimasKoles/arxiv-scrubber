from __future__ import annotations

from arxiv_scrubber.adapters.arxiv.ratelimit import RateLimiter


def test_rate_limiter_waits_until_three_seconds_since_the_prior_request() -> None:
    clock = FakeClock()
    limiter = RateLimiter(clock=clock.now, sleep=clock.sleep)

    limiter.wait()
    clock.value = 1.25
    limiter.wait()

    assert clock.sleeps == [1.75]


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.value += seconds
