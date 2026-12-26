"""Per-user chat rate limiting for the shared agent-turn entry point."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from math import ceil

from dotenv import load_dotenv
from fastapi import HTTPException, status
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class RateLimitExceeded(HTTPException):
    """Raised when an authenticated employee exceeds the chat rate limit."""

    def __init__(self, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"code": "RATE_LIMITED", "message": "Too many requests."},
            headers={"Retry-After": str(retry_after)},
        )


class SlidingWindowRateLimiter:
    """Thread-safe process-local sliding-window limiter."""

    def __init__(self, limit: int = 20, window_seconds: int = 60) -> None:
        if limit < 1 or window_seconds < 1:
            raise ValueError("limit and window_seconds must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._last_cleanup = 0.0

    def check(self, key: str, *, now: float | None = None) -> int:
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds
        with self._lock:
            if current - self._last_cleanup >= self.window_seconds:
                for old_key, old_hits in list(self._hits.items()):
                    while old_hits and old_hits[0] <= cutoff:
                        old_hits.popleft()
                    if not old_hits:
                        self._hits.pop(old_key, None)
                self._last_cleanup = current
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, ceil(hits[0] + self.window_seconds - current))
            hits.append(current)
            return 0


def _configured_limit() -> int:
    load_dotenv(_PROJECT_ROOT / ".env", override=False)
    value = int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "20"))
    if value < 1:
        raise ValueError("RATE_LIMIT_CHAT_PER_MIN must be at least 1.")
    return value


chat_rate_limiter = SlidingWindowRateLimiter(_configured_limit())


def enforce_chat_rate_limit(employee_id: str, limiter: SlidingWindowRateLimiter | None = None) -> None:
    active_limiter = limiter or chat_rate_limiter
    retry_after = active_limiter.check(employee_id)
    if retry_after:
        raise RateLimitExceeded(retry_after)


__all__ = [
    "RateLimitExceeded",
    "SlidingWindowRateLimiter",
    "chat_rate_limiter",
    "enforce_chat_rate_limit",
]
