"""Authenticated chat endpoint."""

from __future__ import annotations

import asyncio
import json
import logging
from uuid import uuid4
from typing import Callable

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.auth.agent_context import build_context_for_user
from app.auth.dependencies import get_current_user_for_state_change
from app.auth.service import UserIdentity
from app.chat.schemas import ChatCitation, ChatRequest, ChatResponse
from app.security.concurrency import agent_runs
from services.agent_service import (
    StatusEventHandler,
    ToolEventHandler,
    run_agent,
)
from services.session_store import SessionAccessError

router = APIRouter(tags=["chat"])
logger = logging.getLogger(__name__)

_STREAM_ERROR_MESSAGES = {
    "UNAUTHENTICATED": "Authentication required.",
    "FORBIDDEN": "Request could not be verified or is not authorized.",
    "NOT_FOUND": "Resource not found.",
    "VALIDATION_ERROR": "Request input is invalid.",
    "RATE_LIMITED": "Too many requests.",
    "UPSTREAM_UNAVAILABLE": "The requested service is temporarily unavailable.",
    "INTERNAL": "We could not safely complete this request.",
}
_STREAM_STATUS_CODES = {
    401: "UNAUTHENTICATED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMITED",
    503: "UPSTREAM_UNAVAILABLE",
}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _stream_error(exc: Exception) -> dict:
    if isinstance(exc, HTTPException):
        code = _STREAM_STATUS_CODES.get(exc.status_code, "INTERNAL")
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        if detail.get("code") == code:
            code = detail["code"]
    else:
        code = "INTERNAL"
        logger.error("Chat stream failed type=%s", type(exc).__name__)
    return {"error": {"code": code, "message": _STREAM_ERROR_MESSAGES[code]}}


async def _run_chat_turn(
    payload: ChatRequest,
    user: UserIdentity,
    *,
    on_tool_event: ToolEventHandler | None = None,
    on_status_event: StatusEventHandler | None = None,
) -> ChatResponse:
    conversation_id = payload.conversation_id or uuid4().hex
    context = build_context_for_user(
        user,
        conversation_id=conversation_id,
        channel="text",
    )
    try:
        with agent_runs.slot(user.employee_id):
            result = await run_agent(
                payload.message,
                context,
                on_tool_event=on_tool_event,
                on_status_event=on_status_event,
            )
    except SessionAccessError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NOT_FOUND", "message": "Conversation not found."},
        ) from None

    if len(result.citation_ids) != len(result.citations):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "INTERNAL", "message": "We could not safely complete this request."},
        )

    citations = [
        ChatCitation(
            citation_id=str(citation_id),
            document_id=citation.document_id,
            document_title=citation.document_title,
            section=citation.section_path,
            version=citation.version,
        )
        for citation_id, citation in zip(
            result.citation_ids, result.citations, strict=True
        )
    ]
    return ChatResponse(
        conversation_id=conversation_id,
        answer=result.answer,
        citations=citations,
        partial=result.partial,
        failed_sources=result.failed_sources,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    user: UserIdentity = Depends(get_current_user_for_state_change),
) -> ChatResponse:
    """Run one authenticated text turn through the shared Agent Service."""
    return await _run_chat_turn(payload, user)


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    user: UserIdentity = Depends(get_current_user_for_state_change),
) -> StreamingResponse:
    """Stream graph status stages and tool-call lifecycle events, then the final answer."""
    queue: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()

    async def on_status_event(stage: str) -> None:
        queue.put_nowait(("status", {"stage": stage}))

    async def on_tool_event(tool: str, state: str) -> None:
        # Tool names are allowlisted inside Agent Service; never stream arguments.
        queue.put_nowait(("tool", {"tool": tool, "status": state}))

    async def body():
        turn = asyncio.create_task(
            _run_chat_turn(
                payload,
                user,
                on_tool_event=on_tool_event,
                on_status_event=on_status_event,
            )
        )
        try:
            while not turn.done() or not queue.empty():
                try:
                    event_name, event = await asyncio.wait_for(
                        queue.get(), timeout=0.2
                    )
                except TimeoutError:
                    continue
                yield _sse(event_name, event)

            result = await turn
            yield _sse("final", result.model_dump(mode="json"))
        except asyncio.CancelledError:
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
            raise
        except Exception as exc:  # stream errors use the same safe public envelope
            yield _sse("error", _stream_error(exc))
        finally:
            if not turn.done():
                turn.cancel()
                await asyncio.gather(turn, return_exceptions=True)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


__all__ = ["router"]
