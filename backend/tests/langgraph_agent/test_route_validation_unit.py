"""Unit tests for route-combination validation (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.models.schema import (  # noqa: E402
    InvalidRouteCombinationError,
    RouteDecision,
    validate_route_combination,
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
def test_validate_route_combination_accepts_valid(routes, expected) -> None:
    assert validate_route_combination(routes) == expected
    decision = RouteDecision(routes=routes, reason="test")
    assert decision.routes == expected


@pytest.mark.parametrize(
    "routes",
    [
        [],
        ["RAG", "RAG"],
        ["MCP", "MCP"],
        ["RAG", "REJECT"],
        ["MCP", "CLARIFY"],
        ["REJECT", "CLARIFY"],
        ["RAG", "MCP", "REJECT"],
        ["UNKNOWN"],
        ["RAG", "UNKNOWN"],
    ],
)
def test_validate_route_combination_rejects_invalid(routes) -> None:
    with pytest.raises(InvalidRouteCombinationError):
        validate_route_combination(routes)
    with pytest.raises(ValidationError):
        RouteDecision(routes=routes, reason="test")
