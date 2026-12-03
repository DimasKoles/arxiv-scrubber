"""Process-wide request pacing for arXiv hosts."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Keep requests at least a configured interval apart."""

    def __init__(
        self,
        minimum_interval: float = 3.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._minimum_interval = minimum_interval
        self._clock = clock
        self._sleep = sleep
        self._last_request_at: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Wait until sending the next request is polite."""
        with self._lock:
            if self._last_request_at is not None:
                remaining = self._minimum_interval - (self._clock() - self._last_request_at)
                if remaining > 0:
                    self._sleep(remaining)
            self._last_request_at = self._clock()


process_rate_limiter = RateLimiter()
