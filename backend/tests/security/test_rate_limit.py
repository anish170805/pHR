from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.security.rate_limit import (  # noqa: E402
    RateLimitExceeded,
    SlidingWindowRateLimiter,
    enforce_chat_rate_limit,
)


def test_sliding_window_allows_limit_then_returns_retry_after() -> None:
    limiter = SlidingWindowRateLimiter(limit=2, window_seconds=60)
    assert limiter.check("E102", now=10) == 0
    assert limiter.check("E102", now=20) == 0
    assert limiter.check("E102", now=30) == 40
    assert limiter.check("E103", now=30) == 0
    assert limiter.check("E102", now=71) == 0


def test_chat_limit_raises_controlled_exception() -> None:
    limiter = SlidingWindowRateLimiter(limit=1)
    enforce_chat_rate_limit("E102", limiter)
    with pytest.raises(RateLimitExceeded) as error:
        enforce_chat_rate_limit("E102", limiter)
    assert error.value.retry_after >= 1
    assert "E102" not in str(error.value)
