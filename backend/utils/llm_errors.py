"""Provider-independent LLM invocation and bounded retry handling."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)
MAX_LLM_ATTEMPTS = 3

# Mistakes in our own code. These must surface, not look like an outage.
_PROGRAMMING_ERRORS = (TypeError, AttributeError, KeyError, NameError)


class FailureKind(str, Enum):
    BAD_OUTPUT = "bad_output"  # unusable answer: ask the same model again
    UNAVAILABLE = "unavailable"  # timeout, rate limit, network, server error
    MISCONFIGURED = "misconfigured"  # wrong key, permission or model name


class LLMCallError(RuntimeError):
    """An LLM call failed. ``kind`` says why, without provider details."""

    def __init__(self, kind: FailureKind, *, attempts: int = 1):
        super().__init__(kind.value)
        self.kind = kind
        self.attempts = attempts


def _status_code(exc: BaseException) -> int | None:
    """Find an HTTP status on the error or on the errors that caused it."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for name in ("status_code", "code"):
            value = getattr(current, name, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
        current = current.__cause__ or current.__context__
    return None


def classify_llm_error(exc: BaseException) -> FailureKind:
    status = _status_code(exc)
    if status in (401, 403, 404):
        return FailureKind.MISCONFIGURED
    if status in (400, 422):  # e.g. the model produced invalid JSON
        return FailureKind.BAD_OUTPUT
    if status is None and isinstance(exc, ValueError):  # parsing / validation
        return FailureKind.BAD_OUTPUT
    return FailureKind.UNAVAILABLE


def invoke_llm(
    llm: Any,
    messages: list,
    *,
    parse: Callable[[Any], Any] | None = None,
    attempts: int = MAX_LLM_ATTEMPTS,
    label: str = "LLM",
) -> Any:
    """Invoke an LLM up to three total times for bad output or transient errors.

    Misconfiguration errors are not retried. Provider SDK retries are disabled
    by ``utils.config`` so this application-level limit is the actual cap.
    """
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("attempts must be an integer >= 1.")
    attempts = min(attempts, MAX_LLM_ATTEMPTS)
    kind = FailureKind.UNAVAILABLE
    for attempt in range(1, attempts + 1):
        try:
            result = llm.invoke(messages)
            if parse is not None:
                return parse(result)
            if result is None:
                raise ValueError("empty model output")
            return result
        except _PROGRAMMING_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001 - any provider's errors
            kind = classify_llm_error(exc)
            # Type only: provider messages can contain prompts or keys.
            logger.warning(
                "%s attempt %d/%d failed: %s (%s)",
                label,
                attempt,
                attempts,
                type(exc).__name__,
                kind.value,
            )
            if kind is FailureKind.MISCONFIGURED:
                break
    raise LLMCallError(kind, attempts=attempt) from None


def _attempt_budget(remaining: int, later_models: int) -> int:
    """Share the total attempt cap while reserving a try for each fallback."""
    if later_models == 0:
        return remaining
    usable = remaining - min(later_models, remaining - 1)
    return min(2, usable) if usable >= 1 else 0


def invoke_llm_chain(
    llms: Sequence[Callable[[], Any]],
    messages: list,
    *,
    parse: Callable[[Any], Any] | None = None,
    attempts: int = MAX_LLM_ATTEMPTS,
    label: str = "LLM",
) -> Any:
    """Invoke a primary model, then fall back to later configured models.

    Every builder returns a model for one role. All models share the same
    bounded call cap (``MAX_LLM_ATTEMPTS``). Bad output retries the same
    model; unavailable or misconfigured providers hand off to the next
    model while attempts remain.
    """
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise ValueError("attempts must be an integer >= 1.")
    builders = list(llms)
    if not builders:
        raise ValueError("at least one LLM builder is required.")
    remaining = min(attempts, MAX_LLM_ATTEMPTS)
    last_error: LLMCallError | None = None

    for index, build in enumerate(builders):
        if remaining < 1:
            break
        later = len(builders) - index - 1
        model_attempts = _attempt_budget(remaining, later)
        if model_attempts < 1:
            break
        try:
            model = build()
        except ValueError as exc:  # LLMConfigError: provider/model not configured
            last_error = LLMCallError(FailureKind.MISCONFIGURED, attempts=0)
            logger.warning(
                "%s model %d/%d is not configured: %s",
                label,
                index + 1,
                len(builders),
                type(exc).__name__,
            )
            continue
        try:
            return invoke_llm(
                model,
                messages,
                parse=parse,
                attempts=model_attempts,
                label=label,
            )
        except LLMCallError as exc:
            last_error = exc
            if exc.kind is FailureKind.BAD_OUTPUT:
                raise
            remaining -= exc.attempts
            if remaining >= 1 and later > 0:
                logger.warning(
                    "%s model %d/%d unavailable (%s); trying fallback.",
                    label,
                    index + 1,
                    len(builders),
                    exc.kind.value,
                )
    if last_error is not None:
        raise last_error
    raise LLMCallError(FailureKind.UNAVAILABLE, attempts=0)


__all__ = [
    "MAX_LLM_ATTEMPTS",
    "FailureKind",
    "LLMCallError",
    "classify_llm_error",
    "invoke_llm",
    "invoke_llm_chain",
]
