"""Agent Service: the one entry point for text and voice turns."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.security.agent_errors import AgentUnavailableError
from app.security.output_validation import OutputSecurityError
from langgraph_agent.models.context import build_initial_state
from langgraph_agent.models.schema import (
    AgentContext,
    AgentResponse,
    Citation,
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


async def _run_agent_core(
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

    if result.get("response_error") == "GENERATION_FAILED":
        raise AgentUnavailableError()
    if result.get("response_error") in {
        "INVALID_CITATION_REFERENCES",
        "VALIDATION_FAILED",
    } or result.get("execution_status") == "BLOCKED" or (
        not result.get("routes")
        and result.get("routing_reason") == "Router output failed validation."
    ):
        raise OutputSecurityError()
    if not result.get("routes") and result.get("routing_reason") == "Router unavailable.":
        raise AgentUnavailableError()

    retrieved_citations = [
        Citation.model_validate(
            {
                "document_title": chunk["document_title"],
                "document_id": chunk["document_id"],
                "section_path": chunk["section_path"],
                "version": chunk["version"],
            }
        )
        for chunk in result.get("retrieved_chunks") or []
    ]
    return AgentResponse(
        answer=result["response"],
        citations=result.get("citations") or [],
        citation_ids=result.get("citation_ids") or [],
        trusted_retrieved_citations=retrieved_citations,
        partial=result.get("partial", False),
        failed_sources=result.get("failed_sources") or [],
        metadata=ExecutionMetadata(route=result["routes"]),
    )


async def run_agent(
    message: str,
    context: AgentContext,
    *,
    store: SessionStore | None = None,
    graph: Any = None,
    injection_guard: Any = None,
    rate_limiter: Any = None,
) -> AgentResponse:
    """Run a text or voice turn through the shared security pipeline."""
    from app.security.pipeline import secure_agent_turn

    async def invoke(safe_message: str, trusted_context: AgentContext) -> AgentResponse:
        return await _run_agent_core(
            safe_message,
            trusted_context,
            store=store,
            graph=graph,
        )

    return await secure_agent_turn(
        message,
        context,
        agent=invoke,
        injection_guard=injection_guard,
        rate_limiter=rate_limiter,
    )


__all__ = ["get_session_store", "run_agent"]
