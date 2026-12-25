"""Unit tests for provider-independent LLM error classification and retry."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.llm_errors import (  # noqa: E402
    FailureKind,
    LLMCallError,
    classify_llm_error,
    invoke_llm,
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

    caplog.set_level(logging.WARNING, logger="langgraph_agent.llm_errors")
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

    caplog.set_level(logging.WARNING, logger="langgraph_agent.llm_errors")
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
