"""Unit tests for provider-independent LLM error classification and retry."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from utils.llm_errors import (  # noqa: E402
    FailureKind,
    LLMCallError,
    classify_llm_error,
    invoke_llm,
    invoke_llm_chain,
)


class _StatusError(Exception):
    def __init__(self, status_code: int | None = None, *, code=None, message="boom"):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, FailureKind.MISCONFIGURED),
        (403, FailureKind.MISCONFIGURED),
        (404, FailureKind.MISCONFIGURED),
        (400, FailureKind.BAD_OUTPUT),
        (422, FailureKind.BAD_OUTPUT),
        (429, FailureKind.UNAVAILABLE),
        (500, FailureKind.UNAVAILABLE),
        (503, FailureKind.UNAVAILABLE),
    ],
)
def test_classifies_status_on_error(status, expected) -> None:
    assert classify_llm_error(_StatusError(status)) is expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, FailureKind.MISCONFIGURED),
        (403, FailureKind.MISCONFIGURED),
        (404, FailureKind.MISCONFIGURED),
        (400, FailureKind.BAD_OUTPUT),
        (422, FailureKind.BAD_OUTPUT),
        (429, FailureKind.UNAVAILABLE),
        (500, FailureKind.UNAVAILABLE),
    ],
)
def test_classifies_status_on_cause(status, expected) -> None:
    wrapper = RuntimeError("outer")
    wrapper.__cause__ = _StatusError(status)
    assert classify_llm_error(wrapper) is expected


def test_classifies_code_attribute_and_value_error() -> None:
    assert classify_llm_error(_StatusError(code=401)) is FailureKind.MISCONFIGURED
    assert classify_llm_error(ValueError("bad parse")) is FailureKind.BAD_OUTPUT
    assert classify_llm_error(RuntimeError("network")) is FailureKind.UNAVAILABLE


def test_logs_never_contain_exception_message_text(caplog) -> None:
    error = _StatusError(429, message="SECRET_MESSAGE_VALUE sk-key-123")

    class _FailingLLM:
        def invoke(self, messages):
            raise error

    caplog.set_level(logging.WARNING, logger="utils.llm_errors")
    with pytest.raises(LLMCallError) as exc_info:
        invoke_llm(_FailingLLM(), [], attempts=2, label="Router")

    assert "SECRET_MESSAGE_VALUE" not in caplog.text
    assert "sk-key-123" not in caplog.text
    assert "SECRET_MESSAGE_VALUE" not in str(exc_info.value)
    assert "sk-key-123" not in str(exc_info.value)


def test_logs_never_contain_value_error_message_text(caplog) -> None:
    secret = "SECRET_PARSE_PROMPT_TEXT user asked about salaries"
    messages = iter([ValueError(secret), ValueError(secret)])

    class _FailingLLM:
        def invoke(self, messages_arg):
            raise next(messages)

    caplog.set_level(logging.WARNING, logger="utils.llm_errors")
    with pytest.raises(LLMCallError):
        invoke_llm(_FailingLLM(), [], attempts=2, label="Router")

    assert secret not in caplog.text
    assert "ValueError" in caplog.text
    assert "bad_output" in caplog.text


def test_programming_error_not_retried_and_raised() -> None:
    calls = 0

    class _FailingLLM:
        def invoke(self, messages):
            nonlocal calls
            calls += 1
            raise TypeError("secret message")

    with pytest.raises(TypeError):
        invoke_llm(_FailingLLM(), [], attempts=2, label="Router")
    assert calls == 1


class _OutputLLM:
    def __init__(self, *, error: Exception | None = None, result: str = "ok") -> None:
        self.error = error
        self.result = result
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def test_chain_falls_back_when_primary_unavailable() -> None:
    primary = _OutputLLM(error=_StatusError(500))
    fallback = _OutputLLM(result="from fallback")

    result = invoke_llm_chain([lambda: primary, lambda: fallback], [], label="Router")

    assert result == "from fallback"
    assert (primary.calls, fallback.calls) == (2, 1)


def test_chain_falls_back_when_primary_misconfigured() -> None:
    primary = _OutputLLM(error=_StatusError(401))
    fallback = _OutputLLM(result="from fallback")

    result = invoke_llm_chain([lambda: primary, lambda: fallback], [], label="Router")

    assert result == "from fallback"
    assert (primary.calls, fallback.calls) == (1, 1)


def test_chain_falls_back_when_primary_cannot_be_built() -> None:
    def broken_builder():
        raise ValueError("missing API key")

    fallback = _OutputLLM(result="from fallback")

    result = invoke_llm_chain([broken_builder, lambda: fallback], [], label="Router")

    assert result == "from fallback"
    assert fallback.calls == 1


def test_chain_retries_bad_output_on_same_model_without_fallback() -> None:
    primary = _OutputLLM(error=ValueError("invalid structured output"))
    fallback = _OutputLLM(result="from fallback")

    with pytest.raises(LLMCallError) as exc_info:
        invoke_llm_chain([lambda: primary, lambda: fallback], [], label="Router")

    assert exc_info.value.kind is FailureKind.BAD_OUTPUT
    assert primary.calls == 2
    assert fallback.calls == 0


def test_chain_respects_total_attempt_cap_across_models() -> None:
    primary = _OutputLLM(error=_StatusError(500))
    fallback = _OutputLLM(error=_StatusError(503))

    with pytest.raises(LLMCallError) as exc_info:
        invoke_llm_chain([lambda: primary, lambda: fallback], [], label="Router")

    assert exc_info.value.kind is FailureKind.UNAVAILABLE
    assert primary.calls == 2
    assert fallback.calls == 1
