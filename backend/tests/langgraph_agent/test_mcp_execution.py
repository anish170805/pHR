"""Unit tests for MCP client timeout and node-level transient retries."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.node_logics.mcp_execution import (  # noqa: E402
    _load_default_caller,
    execute_mcp_tool,
)


def test_retries_transient_error_then_succeeds() -> None:
    calls = []

    async def fake_call(employee_id, tool, args, *, timeout_seconds=None):
        calls.append((employee_id, tool, args))
        if len(calls) == 1:
            return {"tool": tool, "ok": False, "data": None, "error_code": "TIMEOUT"}
        return {"tool": tool, "ok": True, "data": {"ok": 1}, "error_code": None}

    result = asyncio.run(
        execute_mcp_tool(
            "E102",
            "get_my_leave_balance",
            {},
            call=fake_call,
            max_attempts=2,
            backoff_seconds=0,
        )
    )
    assert result["ok"] is True
    assert len(calls) == 2


def test_does_not_retry_forbidden() -> None:
    calls = []

    async def fake_call(employee_id, tool, args, *, timeout_seconds=None):
        calls.append(tool)
        return {"tool": tool, "ok": False, "data": None, "error_code": "FORBIDDEN"}

    result = asyncio.run(
        execute_mcp_tool(
            "E102",
            "get_employee_leave_balance",
            {"employee_id": "E103"},
            call=fake_call,
            max_attempts=3,
            backoff_seconds=0,
        )
    )
    assert result["error_code"] == "FORBIDDEN"
    assert len(calls) == 1


def test_client_times_out_with_controlled_error(monkeypatch) -> None:
    call_tool = _load_default_caller()
    module = call_tool.__globals__

    async def slow_call(employee_id, tool, args):
        await asyncio.sleep(1)
        return {"tool": tool, "ok": True, "data": None, "error_code": None}

    monkeypatch.setitem(module, "_call_tool_once", slow_call)
    result = asyncio.run(
        call_tool("E102", "get_my_profile", {}, timeout_seconds=0.01)
    )
    assert result == {
        "tool": "get_my_profile",
        "ok": False,
        "data": None,
        "error_code": "TIMEOUT",
    }
