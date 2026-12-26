"""Per-user limit on concurrent agent runs, shared by text and voice."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

from app.security.rate_limit import RateLimitExceeded

load_dotenv(Path(__file__).resolve().parents[3] / ".env", override=False)


class ConcurrencyLimiter:
    """Use from one asyncio loop only."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._active: dict[str, int] = {}

    @contextmanager
    def slot(self, key: str):
        if self._active.get(key, 0) >= self.limit:
            raise RateLimitExceeded(1)
        self._active[key] = self._active.get(key, 0) + 1
        try:
            yield
        finally:
            self._active[key] -= 1
            if not self._active[key]:
                del self._active[key]


agent_runs = ConcurrencyLimiter(
    int(os.getenv("MAX_CONCURRENT_AGENT_RUNS_PER_USER", "2"))
)
