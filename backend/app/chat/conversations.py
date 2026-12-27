"""Authenticated conversation history endpoints (text chat only)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status

from app.auth.dependencies import (
    get_current_user,
    get_current_user_for_state_change,
)
from app.auth.service import UserIdentity
from app.chat.schemas import (
    ConversationListResponse,
    ConversationMessage,
    ConversationSummary,
    ConversationTranscript,
    RenameConversationRequest,
)
from services.conversation_store import get_conversation_store

router = APIRouter(prefix="/conversations", tags=["conversations"])

_CONVERSATION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"


def _not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail={"code": "NOT_FOUND", "message": "Conversation not found."},
    )


@router.get("", response_model=ConversationListResponse)
async def list_conversations(
    limit: int = Query(default=50, ge=1, le=100),
    user: UserIdentity = Depends(get_current_user),
) -> ConversationListResponse:
    """List the signed-in employee's previous text chats, newest first."""
    rows = await get_conversation_store().list_for_employee(user.employee_id, limit)
    return ConversationListResponse(
        conversations=[
            ConversationSummary(
                conversation_id=row["conversation_id"],
                title=row["title"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]
    )


@router.get(
    "/{conversation_id}/messages",
    response_model=ConversationTranscript,
)
async def conversation_messages(
    conversation_id: str = Path(
        min_length=1, max_length=128, pattern=_CONVERSATION_ID_PATTERN
    ),
    user: UserIdentity = Depends(get_current_user),
) -> ConversationTranscript:
    """Load one owned conversation's transcript for display and continuation."""
    result = await get_conversation_store().transcript(
        conversation_id, user.employee_id
    )
    if result is None:
        raise _not_found()
    conversation = result["conversation"]
    return ConversationTranscript(
        conversation_id=conversation["conversation_id"],
        title=conversation["title"],
        created_at=conversation["created_at"],
        updated_at=conversation["updated_at"],
        messages=[
            ConversationMessage(
                id=message["id"],
                role=message["role"],
                content=message["content"],
                citations=message.get("citations") or [],
                partial=message.get("partial", False),
                failed_sources=message.get("failed_sources") or [],
                created_at=message["created_at"],
            )
            for message in result["messages"]
        ],
    )


@router.patch("/{conversation_id}", response_model=ConversationSummary)
async def rename_conversation(
    payload: RenameConversationRequest,
    conversation_id: str = Path(
        min_length=1, max_length=128, pattern=_CONVERSATION_ID_PATTERN
    ),
    user: UserIdentity = Depends(get_current_user_for_state_change),
) -> ConversationSummary:
    """Rename one owned conversation."""
    row = await get_conversation_store().rename(
        conversation_id, user.employee_id, payload.title
    )
    if row is None:
        raise _not_found()
    return ConversationSummary(
        conversation_id=row["conversation_id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: str = Path(
        min_length=1, max_length=128, pattern=_CONVERSATION_ID_PATTERN
    ),
    user: UserIdentity = Depends(get_current_user_for_state_change),
) -> Response:
    """Delete one owned conversation and its messages."""
    deleted = await get_conversation_store().delete(
        conversation_id, user.employee_id
    )
    if not deleted:
        raise _not_found()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__ = ["router"]
