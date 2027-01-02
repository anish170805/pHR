"""Safe per-turn timing collection.

Only fixed stage names and durations are logged; never message content.
"""

from __future__ import annotations

import itertools
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_turn_timings: ContextVar[dict[str, float] | None] = ContextVar(
    "phr_turn_timings", default=None
)
_turn_counter = itertools.count(1)
_turn_counter_lock = threading.Lock()


def next_turn_number() -> int:
    with _turn_counter_lock:
        return next(_turn_counter)


def begin_turn_timings() -> dict[str, float]:
    timings: dict[str, float] = {}
    _turn_timings.set(timings)
    return timings


def record_timing(stage: str, elapsed_ms: float) -> None:
    timings = _turn_timings.get()
    if timings is not None:
        timings[stage] = timings.get(stage, 0.0) + float(elapsed_ms)


@contextmanager
def timed_stage(stage: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        record_timing(stage, (time.perf_counter() - started) * 1000.0)


def format_timings(timings: dict[str, float]) -> str:
    return " ".join(
        f"{stage}_ms={elapsed:.1f}" for stage, elapsed in timings.items()
    )


__all__ = [
    "begin_turn_timings",
    "format_timings",
    "next_turn_number",
    "record_timing",
    "timed_stage",
]
