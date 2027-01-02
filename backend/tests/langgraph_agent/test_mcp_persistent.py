"""Persistent MCP stdio session reuse and recovery tests (no real subprocess)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.node_logics.mcp_execution import (  # noqa: E402
    load_mcp_client_module,
)


class _FakeStdio:
    def __init__(self, state) -> None:
        self.state = state

    async def __aenter__(self):
        self.state["starts"] += 1
        return (object(), object())

    async def __aexit__(self, *_exc):
        return False


class _FakeSession:
    def __init__(self, read, write, state) -> None:
        self.state = state

    async def __aenter__(self):
        self.state["sessions"] += 1
        return self

    async def __aexit__(self, *_exc):
        return False

    async def initialize(self):
        self.state["initializes"] += 1
        if self.state.get("fail_initialize"):
            self.state["fail_initialize"] -= 1
            raise RuntimeError("startup failed")

    async def call_tool(self, tool, args, *, meta):
        self.state["calls"].append((tool, dict(args), dict(meta)))
        if self.state.get("slow_first"):
            self.state["slow_first"] -= 1
            await asyncio.sleep(1.0)
        if self.state.get("fail_call"):
            self.state["fail_call"] -= 1
            raise RuntimeError("transport broke")
        return SimpleNamespace(
            isError=False,
            content=[
                SimpleNamespace(
                    text=json.dumps(
                        {"tool": tool, "ok": True, "data": dict(args), "error_code": None}
                    )
                )
            ],
        )


def _install_fakes(monkeypatch, client_module):
    state = {
        "starts": 0,
        "sessions": 0,
        "initializes": 0,
        "calls": [],
        "fail_initialize": 0,
        "fail_call": 0,
        "slow_first": 0,
    }

    def fake_stdio_client(_params):
        return _FakeStdio(state)

    def fake_client_session(read, write):
        return _FakeSession(read, write, state)

    monkeypatch.setattr(client_module, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(client_module, "ClientSession", fake_client_session)
    return state


def test_reuses_single_persistent_mcp_process(monkeypatch) -> None:
    client = load_mcp_client_module()
    state = _install_fakes(monkeypatch, client)

    async def scenario():
        try:
            first = await client.call_tool("E102", "get_my_profile", {})
            second = await client.call_tool(
                "E103", "get_my_leave_balance", {"leave_type": "casual"}
            )
            return first, second
        finally:
            await client.shutdown_mcp_session()

    first, second = asyncio.run(scenario())
    assert first["ok"] is True
    assert second["ok"] is True
    assert state["starts"] == 1
    assert state["sessions"] == 1
    assert state["initializes"] == 1
    assert state["calls"] == [
        ("get_my_profile", {}, {"employee_id": "E102"}),
        (
            "get_my_leave_balance",
            {"leave_type": "casual"},
            {"employee_id": "E103"},
        ),
    ]


def test_warmup_failure_is_recovered_by_next_start(monkeypatch) -> None:
    client = load_mcp_client_module()
    state = _install_fakes(monkeypatch, client)
    state["fail_initialize"] = 1

    async def scenario():
        assert await client.call_tool("E102", "get_my_profile", {}) == {
            "tool": "get_my_profile",
            "ok": False,
            "data": None,
            "error_code": "UPSTREAM_ERROR",
        }
        result = await client.call_tool("E102", "get_my_profile", {})
        await client.shutdown_mcp_session()
        return result

    result = asyncio.run(scenario())
    assert result["ok"] is True
    assert state["starts"] == 2
    assert state["initializes"] == 2


def test_transport_failure_replaces_session_for_next_call(monkeypatch) -> None:
    client = load_mcp_client_module()
    state = _install_fakes(monkeypatch, client)
    state["fail_call"] = 1

    async def scenario():
        failed = await client.call_tool("E102", "get_my_profile", {})
        recovered = await client.call_tool("E102", "get_my_profile", {})
        await client.shutdown_mcp_session()
        return failed, recovered

    failed, recovered = asyncio.run(scenario())
    assert failed["error_code"] == "UPSTREAM_ERROR"
    assert recovered["ok"] is True
    assert state["starts"] == 2


def test_timeout_replaces_session_for_next_call(monkeypatch) -> None:
    client = load_mcp_client_module()
    state = _install_fakes(monkeypatch, client)
    state["slow_first"] = 1

    async def scenario():
        timed_out = await client.call_tool(
            "E102", "get_my_profile", {}, timeout_seconds=0.01
        )
        recovered = await client.call_tool("E102", "get_my_profile", {})
        await client.shutdown_mcp_session()
        return timed_out, recovered

    timed_out, recovered = asyncio.run(scenario())
    assert timed_out["error_code"] == "TIMEOUT"
    assert recovered["ok"] is True
    assert state["starts"] == 2
