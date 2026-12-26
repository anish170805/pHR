"""Unit tests for route-combination validation and router retry behavior."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.node_logics import routing  # noqa: E402
from langgraph_agent.models.schema import (  # noqa: E402
    InvalidRouteCombinationError,
    RouteDecision,
    validate_route_combination,
)

STATE = {
    "user_message": "How many casual leaves do I have?",
    "conversation_context": [],
}


class _FakeStructuredLLM:
    def __init__(self, outputs: list[object]) -> None:
        self.outputs = list(outputs)
        self.calls = 0

    def invoke(self, messages: list[object]) -> object:
        self.calls += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


class _FakeLLMFactory:
    def __init__(self, structured_llm: _FakeStructuredLLM) -> None:
        self.structured_llm = structured_llm

    def with_structured_output(self, schema, *, method: str):
        assert schema is RouteDecision
        assert method == "json_schema"
        return self.structured_llm


class _UnexpectedFallbackFactory:
    def with_structured_output(self, schema, *, method: str):
        raise TypeError("fallback should not be called")


def _patch_llm(monkeypatch, structured_llm: _FakeStructuredLLM) -> None:
    monkeypatch.setattr(
        routing,
        "get_router_llm",
        lambda: _FakeLLMFactory(structured_llm),
    )
    monkeypatch.setattr(
        routing,
        "get_router_fallback_llm",
        _UnexpectedFallbackFactory,
    )


@pytest.mark.parametrize(
    ("routes", "expected"),
    [
        (["RAG"], ["RAG"]),
        (["MCP"], ["MCP"]),
        (["RAG", "MCP"], ["RAG", "MCP"]),
        (["MCP", "RAG"], ["MCP", "RAG"]),
        (["REJECT"], ["REJECT"]),
        (["CLARIFY"], ["CLARIFY"]),
    ],
)
def test_validate_route_combination_accepts_allowed(routes, expected) -> None:
    assert validate_route_combination(routes) == expected
    decision = RouteDecision(routes=routes, reason="test")
    assert decision.routes == expected


@pytest.mark.parametrize(
    "routes",
    [
        [],
        ["RAG", "RAG"],
        ["RAG", "REJECT"],
        ["MCP", "CLARIFY"],
        ["REJECT", "CLARIFY"],
        ["RAG", "MCP", "REJECT"],
        ["RAG", "MCP", "CLARIFY"],
    ],
)
def test_validate_route_combination_rejects_invalid(routes) -> None:
    with pytest.raises(InvalidRouteCombinationError):
        validate_route_combination(routes)
    with pytest.raises(ValidationError):
        RouteDecision(routes=routes, reason="test")


def test_intent_router_retries_once_on_invalid_combination(monkeypatch) -> None:
    structured_llm = _FakeStructuredLLM(
        [
            {"routes": ["RAG", "REJECT"], "reason": "bad"},
            {"routes": ["MCP"], "reason": "personal leave balance"},
        ]
    )
    _patch_llm(monkeypatch, structured_llm)

    result = routing.intent_router(STATE)

    assert result == {
        "routes": ["MCP"],
        "routing_reason": "personal leave balance",
    }
    assert structured_llm.calls == 2


def test_intent_router_returns_controlled_failure_after_retry(monkeypatch) -> None:
    structured_llm = _FakeStructuredLLM(
        [
            {"routes": ["MCP", "CLARIFY"], "reason": "bad one"},
            {"routes": ["RAG", "MCP", "REJECT"], "reason": "bad two"},
        ]
    )
    _patch_llm(monkeypatch, structured_llm)

    result = routing.intent_router(STATE)

    assert result == {
        "routes": [],
        "routing_reason": routing.CONTROLLED_FAILURE_REASON,
    }
    assert structured_llm.calls == 2


def test_intent_router_retries_after_pydantic_validation_error(monkeypatch) -> None:
    invalid = ValidationError.from_exception_data(
        "RouteDecision",
        [{"type": "value_error", "loc": ("routes",), "input": [], "ctx": {"error": ValueError("bad")}}],
    )
    structured_llm = _FakeStructuredLLM(
        [
            invalid,
            {"routes": ["RAG"], "reason": "policy entitlement"},
        ]
    )
    _patch_llm(monkeypatch, structured_llm)

    result = routing.intent_router(STATE)

    assert result == {"routes": ["RAG"], "routing_reason": "policy entitlement"}
    assert structured_llm.calls == 2
