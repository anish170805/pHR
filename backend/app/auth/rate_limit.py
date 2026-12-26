"""Thread-safe process-local login rate limiter."""

from __future__ import annotations

import threading
import time
from collections import deque
from math import ceil


class LoginRateLimiter:
    def __init__(self, limit: int = 5, window_seconds: int = 60) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._attempts: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._last_cleanup = 0.0

    def check(self, key: str, *, now: float | None = None, limit: int | None = None) -> int:
        current = time.monotonic() if now is None else now
        active_limit = self.limit if limit is None else limit
        if active_limit < 1:
            raise ValueError("limit must be at least 1.")
        cutoff = current - self.window_seconds
        with self._lock:
            if current - self._last_cleanup >= self.window_seconds:
                for client_key, bucket in list(self._attempts.items()):
                    while bucket and bucket[0] <= cutoff:
                        bucket.popleft()
                    if not bucket:
                        self._attempts.pop(client_key, None)
                self._last_cleanup = current
            attempts = self._attempts.setdefault(key, deque())
            while attempts and attempts[0] <= cutoff:
                attempts.popleft()
            if not attempts:
                self._attempts.pop(key, None)
                attempts = deque()
                self._attempts[key] = attempts
            if len(attempts) >= active_limit:
                return max(1, ceil(attempts[0] + self.window_seconds - current))
            attempts.append(current)
            return 0


login_rate_limiter = LoginRateLimiter()
