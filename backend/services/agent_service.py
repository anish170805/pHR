"""Agent Service: the one entry point for text and voice turns."""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Awaitable, Callable

from dotenv import load_dotenv
from langchain_core.callbacks import AsyncCallbackHandler

from app.security.agent_errors import AgentUnavailableError
from app.security.output_validation import OutputSecurityError
from langgraph_agent.events import PUBLIC_STAGES, STATUS_EVENT, TOOL_EVENT
from langgraph_agent.models.context import build_initial_state
from langgraph_agent.models.schema import (
    AgentContext,
    AgentResponse,
    Citation,
    ExecutionMetadata,
)
from utils.timing import (
    begin_turn_timings,
    format_timings,
    next_turn_number,
    timed_stage,
)

from .conversation_store import ConversationStore, get_conversation_store
from .session_store import SessionStore

logger = logging.getLogger(__name__)

ToolEventHandler = Callable[[str, str], Awaitable[None]]
StatusEventHandler = Callable[[str], Awaitable[None]]
_PUBLIC_TOOL_NAMES = frozenset(
    {
        "get_my_profile",
        "get_my_leave_balance",
        "get_my_leave_history",
        "get_my_leave_request_status",
        "get_employee_leave_balance",
        "create_ticket",
    }
)


class _AgentEventHandler(AsyncCallbackHandler):
    """Forward only allowlisted progress events, never internal details."""

    def __init__(
        self,
        *,
        on_tool_event: ToolEventHandler | None = None,
        on_status_event: StatusEventHandler | None = None,
    ) -> None:
        self._on_tool_event = on_tool_event
        self._on_status_event = on_status_event

    async def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del run_id, tags, metadata, kwargs
        if not isinstance(data, dict):
            return
        if name == TOOL_EVENT and self._on_tool_event is not None:
            tool = data.get("tool")
            state = data.get("status")
            if tool in _PUBLIC_TOOL_NAMES and state in {"started", "completed", "failed"}:
                await self._on_tool_event(tool, state)
        elif name == STATUS_EVENT and self._on_status_event is not None:
            stage = data.get("stage")
            if stage in PUBLIC_STAGES:
                await self._on_status_event(stage)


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
    store: SessionStore | ConversationStore | None = None,
    graph: Any = None,
    on_tool_event: ToolEventHandler | None = None,
    on_status_event: StatusEventHandler | None = None,
) -> AgentResponse:
    """Run one turn with this conversation's history. ``context`` is trusted."""
    if graph is None:
        from langgraph_agent.graph import graph
    if store is None:
        store = (
            get_conversation_store()
            if context.channel == "text"
            else get_session_store()
        )

    async with store.turn(context) as session:
        state = build_initial_state(context, message, session.history())
        if session.ticket_draft:
            state["ticket_draft"] = dict(session.ticket_draft)
        with timed_stage("agent_graph"):
            if on_tool_event is not None or on_status_event is not None:
                result = await graph.ainvoke(
                    state,
                    config={
                        "callbacks": [
                            _AgentEventHandler(
                                on_tool_event=on_tool_event,
                                on_status_event=on_status_event,
                            )
                        ]
                    },
                )
            else:
                result = await graph.ainvoke(state)
        # A blocked reply was never shown, so nothing may be confirmed against it.
        session.set_ticket_draft(
            None
            if result.get("execution_status") == "BLOCKED"
            else result.get("ticket_draft")
        )
        if _should_remember(result):
            session.append(message, result["response"], result=result)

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
    store: SessionStore | ConversationStore | None = None,
    graph: Any = None,
    injection_guard: Any = None,
    rate_limiter: Any = None,
    on_tool_event: ToolEventHandler | None = None,
    on_status_event: StatusEventHandler | None = None,
) -> AgentResponse:
    """Run a text or voice turn through the shared security pipeline."""
    from app.security.pipeline import secure_agent_turn

    turn_number = next_turn_number()
    timings = begin_turn_timings()
    started = time.perf_counter()

    async def invoke(safe_message: str, trusted_context: AgentContext) -> AgentResponse:
        return await _run_agent_core(
            safe_message,
            trusted_context,
            store=store,
            graph=graph,
            on_tool_event=on_tool_event,
            on_status_event=on_status_event,
        )

    try:
        return await secure_agent_turn(
            message,
            context,
            agent=invoke,
            injection_guard=injection_guard,
            rate_limiter=rate_limiter,
        )
    finally:
        total_ms = (time.perf_counter() - started) * 1000.0
        # Fixed stage names and durations only; never transcript or answer text.
        logger.info(
            "agent_turn_timing turn=%d channel=%s total_ms=%.1f %s",
            turn_number,
            context.channel,
            total_ms,
            format_timings(timings),
        )


__all__ = ["get_conversation_store", "get_session_store", "run_agent"]
