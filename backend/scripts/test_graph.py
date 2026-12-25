"""Check graph source routing and RAG/MCP overlap without external services.

Run from ``backend`` with ``python test_graph.py``.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import threading
from pathlib import Path
from unittest.mock import patch

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.models.context import build_agent_context, build_initial_state


def _context(query: str):
    return build_initial_state(
        build_agent_context(
            employee_id="TEST",
            role="employee",
            permissions=[],
            conversation_id=f"graph-check-{query}",
            channel="text",
        ),
        query,
    )


async def _check() -> None:
    graph_module = importlib.import_module("langgraph_agent.graph")
    parallel_module = importlib.import_module("langgraph_agent.nodes.parallel_node")

    calls: list[str] = []
    barrier = threading.Barrier(2)

    def fake_router(state):
        route = {
            "rag-only": ["RAG"],
            "mcp-only": ["MCP"],
            "both": ["RAG", "MCP"],
        }[state["user_message"]]
        return {"routes": route, "routing_reason": "local graph check"}

    def fake_rag(state):
        calls.append("RAG")
        if state["user_message"] == "both":
            barrier.wait(timeout=3)
        return {"retrieved_chunks": [], "rag_error": None}

    async def fake_mcp(state):
        calls.append("MCP")
        if state["user_message"] == "both":
            await asyncio.to_thread(barrier.wait, 3)
        return {"tool_call": {"tool": "fake"}, "mcp_result": {}, "mcp_error": None}

    def fake_response(state):
        return {"response": "Local graph check passed.", "citations": []}

    with (
        patch.object(graph_module, "intent_router", fake_router),
        patch.object(graph_module, "rag_retrieval", fake_rag),
        patch.object(graph_module, "mcp_execution", fake_mcp),
        patch.object(graph_module, "generate_response", fake_response),
        patch.object(parallel_module, "rag_retrieval", fake_rag),
        patch.object(parallel_module, "mcp_execution", fake_mcp),
    ):
        app = graph_module.build_graph()

        for query, expected in (
            ("rag-only", ["RAG"]),
            ("mcp-only", ["MCP"]),
            ("both", ["RAG", "MCP"]),
        ):
            calls.clear()
            await app.ainvoke(_context(query))
            if sorted(calls) != sorted(expected):
                raise AssertionError(
                    f"{query}: expected calls {expected}, observed {calls}"
                )
            print(f"PASS {query}: called {', '.join(calls)}")

    print("PASS combined RAG and MCP branches reached the concurrency barrier together")


if __name__ == "__main__":
    asyncio.run(_check())
