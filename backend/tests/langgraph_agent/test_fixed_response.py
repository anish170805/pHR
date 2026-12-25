"""Unit tests for fixed_response terminal replies."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.nodes.fixed_response import (  # noqa: E402
    CLARIFY_MESSAGE,
    REJECT_MESSAGE,
    UNAVAILABLE_MESSAGE,
    fixed_response,
)


def test_reject_returns_reject_message_and_no_citations() -> None:
    result = fixed_response({"routes": ["REJECT"]})
    assert result == {"response": REJECT_MESSAGE, "citations": []}


def test_clarify_returns_clarify_message_and_no_citations() -> None:
    result = fixed_response({"routes": ["CLARIFY"]})
    assert result == {"response": CLARIFY_MESSAGE, "citations": []}


def test_empty_routes_returns_unavailable_message_and_no_citations() -> None:
    result = fixed_response({"routes": []})
    assert result == {"response": UNAVAILABLE_MESSAGE, "citations": []}


@pytest.mark.parametrize(
    "routes",
    [["RAG"], ["MCP"], ["RAG", "MCP"], ["MCP", "RAG"]],
)
def test_functional_route_raises_value_error(routes) -> None:
    with pytest.raises(ValueError):
        fixed_response({"routes": routes})
