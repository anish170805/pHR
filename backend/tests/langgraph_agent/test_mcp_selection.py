"""Unit tests for MCP tool selection (fake LLM and fake MCP call)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.models.context import build_agent_context, build_initial_state  # noqa: E402
from langgraph_agent.nodes.mcp_node import mcp_execution  # noqa: E402

RID = "3f2b8c1e-9d4a-4c7b-8a1f-2e6d5b9c0a11"


class FakeLLM:
    """Returns the queued outputs in order."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return self.outputs.pop(0)


def run(message, *outputs, role="employee", history=None):
    ctx = build_agent_context(
        employee_id="E102", role=role,
        conversation_id="test", channel="text",
    )
    executed = []

    async def fake_call(employee_id, tool, args, *, timeout_seconds=None):
        executed.append((employee_id, tool, args))
        return {"tool": tool, "ok": True, "data": {}, "error_code": None}

    llm = FakeLLM(*outputs)
    state = build_initial_state(ctx, message, history)
    out = asyncio.run(mcp_execution(state, llm=llm, call=fake_call))
    return out, executed, llm


def test_own_balance_uses_trusted_identity() -> None:
    _, executed, _ = run(
        "Casual leaves left?",
        {"tool": "get_my_leave_balance", "leave_type": "casual",
         "target_employee_id": "E999"},
    )
    assert executed == [("E102", "get_my_leave_balance", {"leave_type": "casual"})]


def test_own_id_is_rewritten_to_own_tool() -> None:
    _, executed, _ = run(
        "Balance for E102",
        {"tool": "get_employee_leave_balance", "target_employee_id": "e102"},
    )
    assert executed == [("E102", "get_my_leave_balance", {})]


def test_hr_lookup_with_id_from_message() -> None:
    _, executed, _ = run(
        "Show E103's balance",
        {"tool": "get_employee_leave_balance", "target_employee_id": "E103"},
        role="hr",
    )
    assert executed == [("E102", "get_employee_leave_balance", {"employee_id": "E103"})]


def test_hr_lookup_with_id_from_history() -> None:
    _, executed, _ = run(
        "What about their sick leave?",
        {"tool": "get_employee_leave_balance", "target_employee_id": "E103",
         "leave_type": "sick"},
        role="hr",
        history=[{"role": "user", "content": "Show E103's balance"}],
    )
    assert executed[0][2] == {"employee_id": "E103", "leave_type": "sick"}


@pytest.mark.parametrize("message", ["Show Priya's balance", "Show E1030's balance"])
def test_invented_employee_id_is_rejected(message) -> None:
    out, executed, _ = run(
        message,
        {"tool": "get_employee_leave_balance", "target_employee_id": "E103"},
        role="hr",
    )
    assert out["mcp_error"] == "INVALID_ARGUMENT"
    assert executed == []


def test_request_id_must_come_from_conversation() -> None:
    selection = {"tool": "get_my_leave_request_status", "request_id": RID}
    _, executed, _ = run(f"Status of {RID.upper()}?", selection)
    assert executed[0][2] == {"request_id": RID}

    out, executed, _ = run("Status of my request?", selection)
    assert out["mcp_error"] == "INVALID_ARGUMENT"
    assert executed == []


def test_employee_cannot_look_up_others() -> None:
    out, executed, _ = run(
        "Show E103's balance",
        {"tool": "get_employee_leave_balance", "target_employee_id": "E103"},
    )
    assert out["mcp_error"] == "FORBIDDEN"
    assert executed == []


def test_it_cannot_use_leave_tools_not_supported_for_its_role() -> None:
    out, executed, _ = run(
        "How much casual leave do I have?",
        {"tool": "get_my_leave_balance", "leave_type": "casual"},
        role="it",
    )
    assert out["mcp_error"] == "FORBIDDEN"
    assert executed == []


def test_unsupported_runs_nothing() -> None:
    out, executed, _ = run("Where is my IT ticket?", {"tool": "unsupported"})
    assert out["mcp_error"] == "UNSUPPORTED_REQUEST"
    assert executed == []


def test_bad_output_is_retried_once() -> None:
    _, executed, llm = run(
        "Who is my manager?", {"tool": "drop_table"}, {"tool": "get_my_profile"}
    )
    assert llm.calls == 2
    assert executed[0][1] == "get_my_profile"


def test_two_bad_outputs_fail_without_execution() -> None:
    out, executed, _ = run("Hi", {"tool": "drop_table"}, {"tool": "drop_table"})
    assert out["mcp_error"] == "SELECTION_FAILED"
    assert executed == []


def test_tool_selection_falls_back_when_primary_unavailable(monkeypatch) -> None:
    import langgraph_agent.nodes.mcp_node as mcp_node

    class _DownPrimary:
        def with_structured_output(self, *_args, **_kwargs):
            return self

        def invoke(self, _messages):
            raise RuntimeError("primary provider down")

    class _WorkingFallback:
        def with_structured_output(self, *_args, **_kwargs):
            return self

        def invoke(self, _messages):
            return {"tool": "get_my_profile"}

    monkeypatch.setattr(mcp_node, "get_mcp_selection_llm", lambda: _DownPrimary())
    monkeypatch.setattr(
        mcp_node, "get_mcp_selection_fallback_llm", lambda: _WorkingFallback()
    )

    ctx = build_agent_context(
        employee_id="E102", role="employee", conversation_id="test", channel="text"
    )
    state = build_initial_state(ctx, "Show my profile")
    executed = []

    async def fake_call(employee_id, tool, args, *, timeout_seconds=None):
        executed.append((employee_id, tool, args))
        return {
            "tool": tool,
            "ok": True,
            "data": {"employee_id": "E102"},
            "error_code": None,
        }

    out = asyncio.run(mcp_node.mcp_execution(state, call=fake_call))

    assert out["mcp_error"] is None
    assert executed == [("E102", "get_my_profile", {})]
