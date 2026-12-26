"""Authenticated chat endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.agent_context import build_context_for_user
from app.auth.dependencies import get_current_user_for_state_change
from app.auth.service import UserIdentity
from app.chat.schemas import ChatCitation, ChatRequest, ChatResponse
from services.agent_service import run_agent
from services.session_store import SessionAccessError

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    user: UserIdentity = Depends(get_current_user_for_state_change),
) -> ChatResponse:
    """Run one authenticated text turn through the shared Agent Service."""
    context = build_context_for_user(
        user,
        conversation_id=payload.conversation_id,
        channel="text",
    )
    try:
        result = await run_agent(payload.message, context)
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
        conversation_id=payload.conversation_id,
        answer=result.answer,
        citations=citations,
        partial=result.partial,
        failed_sources=result.failed_sources,
    )


__all__ = ["router"]
