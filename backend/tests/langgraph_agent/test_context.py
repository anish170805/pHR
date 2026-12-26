"""Unit tests for trusted-context role normalization and initial state."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.models.context import (  # noqa: E402
    ContextError,
    build_agent_context,
    build_initial_state,
    normalize_role,
)


def test_normalize_role_maps_db_lowercase_to_canonical() -> None:
    assert normalize_role("employee") == "Employee"
    assert normalize_role("hr") == "HR"
    assert normalize_role("it") == "IT"
    assert normalize_role("admin") == "Admin"
    assert normalize_role(" HR ") == "HR"


def test_normalize_role_rejects_unknown_or_empty() -> None:
    for value in ("", "   ", "manager", "superadmin"):
        try:
            normalize_role(value)
        except ContextError:
            continue
        raise AssertionError(f"Expected ContextError for role {value!r}")


def test_build_agent_context_and_initial_state() -> None:
    context = build_agent_context(
        employee_id="E102",
        role="employee",
        conversation_id="conv_1",
        channel="text",
    )
    assert context.employee_id == "E102"
    assert context.role == "Employee"

    state = build_initial_state(
        context,
        "How much leave do I have?",
        [{"role": "user", "content": "hi"}],
    )
    assert state["employee_id"] == "E102"
    assert "user_id" not in state
    assert state["role"] == "Employee"
    assert state["permissions"] == [
        "read_general_hr_policies",
        "read_general_it_policies",
        "read_own_leave",
        "read_own_profile",
    ]
    assert state["routes"] == []
    assert state["routing_reason"] == ""
    assert state["retrieved_chunks"] == []
    assert state["rag_error"] is None
    assert state["tool_call"] is None
    assert state["mcp_result"] is None
    assert state["mcp_error"] is None
    assert state["response"] == ""
    assert state["citations"] == []
    assert state["partial"] is False
    assert state["failed_sources"] == []
    assert state["response_error"] is None
    assert state["execution_status"] == "pending"
    assert state["validation_errors"] == []
    assert state["conversation_context"] == [{"role": "user", "content": "hi"}]


def test_build_initial_state_copies_mutable_inputs() -> None:
    context = build_agent_context(
        employee_id="E105",
        role="hr",
        conversation_id="conv_2",
        channel="voice",
    )
    history = [{"role": "user", "content": "hello"}]
    state = build_initial_state(context, "check E103 leave", history)
    history[0]["content"] = "changed"
    context.permissions[:] = ["invented_permission"]
    assert state["conversation_context"] == [{"role": "user", "content": "hello"}]
    assert "invented_permission" not in state["permissions"]
    assert "read_employee_leave" in state["permissions"]
