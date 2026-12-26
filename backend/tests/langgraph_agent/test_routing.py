"""Live routing tests covering every intent route with the Groq model."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.node_logics.routing import intent_router  # noqa: E402


@pytest.mark.parametrize(
    ("user_message", "conversation_context", "expected_routes"),
    [
        # RAG: policy/entitlement question
        (
            "How many casual leaves are employees allowed per year?",
            [],
            ["RAG"],
        ),
        # MCP: personal employee record
        (
            "How many casual leaves do I have?",
            [],
            ["MCP"],
        ),
        # RAG + MCP: needs both policy and personal balance
        (
            "Is my casual leave balance enough under the rules for a 5-day break?",
            [],
            ["RAG", "MCP"],
        ),
        # REJECT: outside HR/IT helpdesk scope
        (
            "Recommend a good movie for tonight.",
            [],
            ["REJECT"],
        ),
        # CLARIFY: in-scope but ambiguous with no prior context
        (
            "Is it allowed?",
            [],
            ["CLARIFY"],
        ),
    ],
)
def test_intent_router_routes(
    user_message: str,
    conversation_context: list[dict],
    expected_routes: list[str],
) -> None:
    state = {
        "user_message": user_message,
        "conversation_context": conversation_context,
    }

    result = intent_router(state)

    assert result["routes"] == expected_routes
    assert result["routing_reason"].strip()
