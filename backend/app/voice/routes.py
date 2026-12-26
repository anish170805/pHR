"""Authenticated voice session endpoints."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, Field

from app.auth.dependencies import get_current_user_for_state_change
from app.auth.service import UserIdentity
from app.security.rate_limit import RateLimitExceeded, SlidingWindowRateLimiter
from app.voice.livekit_tokens import create_join_token, delete_room
from app.voice.session_store import get_voice_session_store
from app.voice.settings import get_backend_voice_settings
from services.agent_service import get_session_store
from services.session_store import SessionAccessError

router = APIRouter(prefix="/voice", tags=["voice"])
_limiter: SlidingWindowRateLimiter | None = None


class VoiceSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str | None = Field(
        default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$"
    )


class VoiceSessionResponse(BaseModel):
    session_id: str
    conversation_id: str
    livekit_url: str
    livekit_token: str
    room: str


class VoiceEndRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=64)


def _not_found() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, detail={"code": "NOT_FOUND"})


def _check_rate(employee_id: str, limit: int) -> None:
    global _limiter
    if _limiter is None:
        _limiter = SlidingWindowRateLimiter(limit)
    retry_after = _limiter.check(employee_id)
    if retry_after:
        raise RateLimitExceeded(retry_after)


@router.post("/session", response_model=VoiceSessionResponse)
async def create_voice_session(
    payload: VoiceSessionRequest,
    response: Response,
    user: UserIdentity = Depends(get_current_user_for_state_change),
) -> VoiceSessionResponse:
    settings = get_backend_voice_settings()
    _check_rate(user.employee_id, settings.create_per_minute)

    conversation_id = payload.conversation_id or uuid4().hex
    try:
        get_session_store().assert_owner(conversation_id, user.employee_id)
    except SessionAccessError:
        raise _not_found() from None

    session, replaced = get_voice_session_store().create(
        employee_id=user.employee_id,
        auth_session_id=user.session_id,
        conversation_id=conversation_id,
        ttl_seconds=settings.session_ttl_seconds,
    )
    for old in replaced:
        await delete_room(old.room_name, settings)

    response.headers["Cache-Control"] = "no-store"
    return VoiceSessionResponse(
        session_id=session.session_id,
        conversation_id=conversation_id,
        livekit_url=settings.livekit_url,
        livekit_token=create_join_token(session, settings),
        room=session.room_name,
    )


@router.post("/session/end", status_code=status.HTTP_204_NO_CONTENT)
async def end_voice_session(
    payload: VoiceEndRequest,
    user: UserIdentity = Depends(get_current_user_for_state_change),
) -> None:
    session = get_voice_session_store().end(payload.session_id, user.employee_id)
    if session is None:
        raise _not_found()
    await delete_room(session.room_name, get_backend_voice_settings())


__all__ = ["router"]
