"""Agent Service: the one entry point for text and voice turns."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from langgraph_agent.models.context import build_initial_state
from langgraph_agent.models.schema import (
    AgentContext,
    AgentResponse,
    ExecutionMetadata,
)

from .session_store import SessionStore


@lru_cache(maxsize=1)
def get_session_store() -> SessionStore:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    return SessionStore()


def _should_remember(result: dict) -> bool:
    """Skip failed/blocked turns, and rejected text so it never reaches a prompt."""
    return (
        bool(result["routes"])
        and result["routes"] != ["REJECT"]
        and not result.get("response_error")
    )


async def run_agent(
    message: str,
    context: AgentContext,
    *,
    store: SessionStore | None = None,
    graph: Any = None,
) -> AgentResponse:
    """Run one turn with this conversation's history. ``context`` is trusted."""
    if graph is None:
        from langgraph_agent.graph import graph
    if store is None:
        store = get_session_store()

    async with store.turn(context) as session:
        state = build_initial_state(context, message, session.history())
        result = await graph.ainvoke(state)
        if _should_remember(result):
            session.append(message, result["response"])

    return AgentResponse(
        answer=result["response"],
        citations=result.get("citations") or [],
        partial=result.get("partial", False),
        failed_sources=result.get("failed_sources") or [],
        metadata=ExecutionMetadata(route=result["routes"]),
    )


__all__ = ["get_session_store", "run_agent"]
