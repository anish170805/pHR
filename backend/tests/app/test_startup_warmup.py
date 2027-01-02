"""Startup warmup lifecycle and timing-log tests (no external services)."""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app import main as main_module  # noqa: E402
from app import startup_warmup  # noqa: E402
from langgraph_agent.models.context import build_agent_context  # noqa: E402
from services import agent_service  # noqa: E402
from services.session_store import SessionStore  # noqa: E402


def test_warmup_runs_all_phases_and_is_best_effort(monkeypatch, caplog) -> None:
    calls: list[str] = []

    monkeypatch.setattr(
        startup_warmup, "_warm_imports", lambda: calls.append("imports")
    )

    def failing_guard():
        calls.append("nemo_guard")
        raise RuntimeError("provider secret detail")

    monkeypatch.setattr(startup_warmup, "_warm_guard", failing_guard)
    monkeypatch.setattr(startup_warmup, "_warm_rag", lambda: calls.append("rag"))

    async def fake_mcp():
        calls.append("mcp")

    monkeypatch.setattr(startup_warmup, "_warm_mcp", fake_mcp)

    with caplog.at_level("INFO", logger="app.startup_warmup"):
        asyncio.run(startup_warmup.run_startup_warmup())

    assert calls == ["imports", "nemo_guard", "rag", "mcp"]
    assert "stage=imports status=ok" in caplog.text
    assert "stage=nemo_guard status=failed type=RuntimeError" in caplog.text
    assert "provider secret detail" not in caplog.text
    assert "stage=rag status=ok" in caplog.text
    assert "stage=mcp status=ok" in caplog.text


def test_shutdown_closes_mcp_and_rag(monkeypatch) -> None:
    calls: list[str] = []

    async def fake_shutdown_mcp():
        calls.append("mcp")

    monkeypatch.setattr(
        "langgraph_agent.node_logics.mcp_execution.load_mcp_client_module",
        lambda: type(
            "Client",
            (),
            {"shutdown_mcp_session": staticmethod(fake_shutdown_mcp)},
        )(),
    )
    monkeypatch.setattr(
        "rag.retrieval.close_retrieval_resources",
        lambda: calls.append("rag"),
    )

    asyncio.run(startup_warmup.shutdown_startup_resources())
    assert calls == ["mcp", "rag"]


def test_lifespan_starts_background_warmup_when_enabled(monkeypatch) -> None:
    started: list[str] = []

    async def fake_warmup():
        started.append("warmup")
        await asyncio.sleep(10)

    async def fake_shutdown():
        started.append("shutdown")

    monkeypatch.setattr(main_module, "should_skip_startup_warmup", lambda: False)
    monkeypatch.setattr(main_module, "run_startup_warmup", fake_warmup)
    monkeypatch.setattr(main_module, "shutdown_startup_resources", fake_shutdown)
    store = SessionStore(ttl_seconds=60, max_sessions=10)
    monkeypatch.setattr(main_module, "get_session_store", lambda: store)

    with TestClient(main_module.app) as client:
        assert client.get("/health").status_code == 200
        # Startup was not blocked on the background warmup task.
        assert started == ["warmup"]
    assert started == ["warmup", "shutdown"]


def test_lifespan_skips_warmup_when_disabled(monkeypatch) -> None:
    calls: list[str] = []

    async def unexpected_warmup():
        calls.append("warmup")

    async def fake_shutdown():
        calls.append("shutdown")

    monkeypatch.setattr(main_module, "should_skip_startup_warmup", lambda: True)
    monkeypatch.setattr(main_module, "run_startup_warmup", unexpected_warmup)
    monkeypatch.setattr(main_module, "shutdown_startup_resources", fake_shutdown)
    store = SessionStore(ttl_seconds=60, max_sessions=10)
    monkeypatch.setattr(main_module, "get_session_store", lambda: store)

    with TestClient(main_module.app) as client:
        assert client.get("/health").status_code == 200
    assert calls == ["shutdown"]


class _AllowGuard:
    async def is_injection(self, _message: str) -> bool:
        return False


class _Graph:
    def __init__(self, delay: float) -> None:
        self.delay = delay

    async def ainvoke(self, state):
        await asyncio.sleep(self.delay)
        return {
            **state,
            "routes": ["RAG"],
            "response": "ok",
            "response_error": None,
        }


def test_turn_timing_logs_distinguish_consecutive_turns(caplog) -> None:
    store = SessionStore(ttl_seconds=60, max_sessions=10)
    context = build_agent_context(
        employee_id="E102",
        role="employee",
        conversation_id="timing-log",
        channel="text",
    )

    async def scenario():
        return [
            await agent_service.run_agent(
                message,
                context,
                store=store,
                graph=_Graph(delay),
                injection_guard=_AllowGuard(),
            )
            for message, delay in (("first", 0.03), ("second", 0.005))
        ]

    with caplog.at_level("INFO", logger="services.agent_service"):
        asyncio.run(scenario())

    lines = [
        line for line in caplog.text.splitlines()
        if "agent_turn_timing" in line
    ]
    assert len(lines) == 2
    turns = [int(re.search(r"turn=(\d+)", line).group(1)) for line in lines]
    assert turns[1] == turns[0] + 1
    assert "injection_guard_ms=" in lines[0]
    assert "agent_graph_ms=" in lines[0]
    assert "total_ms=" in lines[0]
    assert "agent_graph_ms=" in lines[1]
    first_graph_ms = float(re.search(r"agent_graph_ms=([\d.]+)", lines[0]).group(1))
    second_graph_ms = float(re.search(r"agent_graph_ms=([\d.]+)", lines[1]).group(1))
    assert first_graph_ms > second_graph_ms
    # No user content or answer text in timing logs.
    assert "first" not in caplog.text
    assert "second" not in caplog.text
