"""Unit tests for the intent_router node (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.node_logics import routing  # noqa: E402
from langgraph_agent.models.schema import RouteDecision  # noqa: E402


class _HTTPError(Exception):
    def __init__(self, status_code: int, message: str = "provider error") -> None:
        super().__init__(message)
        self.status_code = status_code


class _FakeStructuredLLM:
    def __init__(self, outputs: list[object]) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[object]] = []

    def invoke(self, messages: list[object]) -> object:
        self.calls.append(list(messages))
        output = self.outputs.pop(0)
        if isinstance(output, BaseException):
            raise output
        return output

    @property
    def call_count(self) -> int:
        return len(self.calls)


class _FakeLLM:
    def __init__(self, structured: _FakeStructuredLLM) -> None:
        self.structured = structured

    def with_structured_output(self, schema, *, method: str):
        assert schema is RouteDecision
        assert method == "json_schema"
        return self.structured


def _unexpected_fallback():
    raise TypeError("router fallback should not be called")


def _patch(
    monkeypatch,
    structured: _FakeStructuredLLM,
    fallback: _FakeStructuredLLM | None = None,
) -> None:
    monkeypatch.setattr(routing, "get_router_llm", lambda: _FakeLLM(structured))
    if fallback is None:
        monkeypatch.setattr(routing, "get_router_fallback_llm", _unexpected_fallback)
    else:
        monkeypatch.setattr(
            routing, "get_router_fallback_llm", lambda: _FakeLLM(fallback)
        )


def _state(user_message: str = "How many casual leaves do I have?") -> dict:
    return {"user_message": user_message, "conversation_context": []}


def test_valid_output_returns_routes_and_reason_only(monkeypatch) -> None:
    structured = _FakeStructuredLLM(
        [{"routes": ["MCP"], "reason": "personal leave balance"}]
    )
    _patch(monkeypatch, structured)

    result = routing.intent_router(_state())

    assert result == {
        "routes": ["MCP"],
        "routing_reason": "personal leave balance",
    }
    assert set(result) == {"routes", "routing_reason"}
    assert structured.call_count == 1


def test_bad_output_then_good_succeeds_after_two_calls(monkeypatch) -> None:
    structured = _FakeStructuredLLM(
        [
            {"routes": ["RAG", "REJECT"], "reason": "bad combination"},
            {"routes": ["RAG"], "reason": "policy entitlement"},
        ]
    )
    _patch(monkeypatch, structured)

    result = routing.intent_router(_state())

    assert result == {"routes": ["RAG"], "routing_reason": "policy entitlement"}
    assert structured.call_count == 2


def test_bad_output_twice_returns_empty_routes_validation_reason(monkeypatch) -> None:
    structured = _FakeStructuredLLM(
        [
            {"routes": ["MCP", "CLARIFY"], "reason": "bad one"},
            {"routes": ["RAG", "MCP", "REJECT"], "reason": "bad two"},
        ]
    )
    _patch(monkeypatch, structured)

    result = routing.intent_router(_state())

    assert result == {
        "routes": [],
        "routing_reason": routing.CONTROLLED_FAILURE_REASON,
    }
    assert "validation" in result["routing_reason"].lower()
    assert structured.call_count == 2


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        _HTTPError(429),
        _HTTPError(500),
    ],
)
def test_transient_or_server_error_unavailable_after_retries(monkeypatch, error) -> None:
    primary = _FakeStructuredLLM([error, error])
    fallback = _FakeStructuredLLM([error])
    _patch(monkeypatch, primary, fallback)

    result = routing.intent_router(_state())

    assert result == {
        "routes": [],
        "routing_reason": routing.UNAVAILABLE_REASON,
    }
    assert primary.call_count == 2
    assert fallback.call_count == 1


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        _HTTPError(429),
        _HTTPError(500),
    ],
)
def test_unavailable_primary_uses_fallback_model(monkeypatch, error) -> None:
    primary = _FakeStructuredLLM([error, error])
    fallback = _FakeStructuredLLM(
        [{"routes": ["RAG"], "reason": "policy entitlement via fallback"}]
    )
    _patch(monkeypatch, primary, fallback)

    result = routing.intent_router(_state())

    assert result == {
        "routes": ["RAG"],
        "routing_reason": "policy entitlement via fallback",
    }
    assert primary.call_count == 2
    assert fallback.call_count == 1


@pytest.mark.parametrize("status", [401, 403, 404])
def test_auth_or_not_found_error_falls_back_to_second_model(monkeypatch, status) -> None:
    primary = _FakeStructuredLLM([_HTTPError(status)])
    fallback = _FakeStructuredLLM(
        [{"routes": ["CLARIFY"], "reason": "fallback after misconfigured primary"}]
    )
    _patch(monkeypatch, primary, fallback)

    result = routing.intent_router(_state())

    assert result == {
        "routes": ["CLARIFY"],
        "routing_reason": "fallback after misconfigured primary",
    }
    assert primary.call_count == 1
    assert fallback.call_count == 1


def test_bad_request_400_then_good_succeeds(monkeypatch) -> None:
    structured = _FakeStructuredLLM(
        [
            _HTTPError(400, "invalid json"),
            {"routes": ["CLARIFY"], "reason": "ambiguous request"},
        ]
    )
    _patch(monkeypatch, structured)

    result = routing.intent_router(_state())

    assert result == {"routes": ["CLARIFY"], "routing_reason": "ambiguous request"}
    assert structured.call_count == 2


def test_type_error_is_raised(monkeypatch) -> None:
    structured = _FakeStructuredLLM([TypeError("programming bug")])
    _patch(monkeypatch, structured)

    with pytest.raises(TypeError):
        routing.intent_router(_state())
    assert structured.call_count == 1


def test_only_last_six_context_messages_sent(monkeypatch) -> None:
    context = [
        {"role": "user", "content": f"old-context-{index}"} for index in range(8)
    ]
    state = {
        "user_message": "What about mine?",
        "conversation_context": context,
    }
    structured = _FakeStructuredLLM(
        [{"routes": ["MCP"], "reason": "personal balance"}]
    )
    _patch(monkeypatch, structured)

    routing.intent_router(state)

    assert structured.call_count == 1
    human_messages = [
        message
        for message in structured.calls[0]
        if isinstance(message, HumanMessage)
    ]
    assert len(human_messages) == 1
    sent = human_messages[0].content
    assert "old-context-0" not in sent
    assert "old-context-1" not in sent
    for index in range(2, 8):
        assert f"old-context-{index}" in sent
