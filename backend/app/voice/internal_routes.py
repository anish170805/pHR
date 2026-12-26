"""Worker-only agent endpoint. Same security pipeline as text chat."""

from __future__ import annotations

import asyncio
import hmac

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.auth import service
from app.auth.agent_context import build_context_for_user
from app.auth.service import UserIdentity
from app.chat.routes import _sse, _stream_error
from app.security.concurrency import agent_runs
from app.voice.session_store import VoiceSession, get_voice_session_store
from app.voice.settings import get_backend_voice_settings
from app.voice.speech import to_spoken_text
from services.agent_service import run_agent
from services.session_store import SessionAccessError

router = APIRouter(prefix="/internal", tags=["internal"], include_in_schema=False)


class InvokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=64)
    room: str = Field(min_length=1, max_length=128)
    participant_identity: str = Field(min_length=1, max_length=128)
    transcript: str = Field(min_length=1, max_length=10000)


def require_service_token(authorization: str | None = Header(default=None)) -> None:
    expected = f"Bearer {get_backend_voice_settings().internal_token}"
    if not hmac.compare_digest((authorization or "").encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, detail={"code": "UNAUTHENTICATED"}
        )


async def resolve_session(payload: InvokeRequest) -> tuple[VoiceSession, UserIdentity]:
    store = get_voice_session_store()
    session = store.get(payload.session_id)
    if (
        session is None
        or session.room_name != payload.room
        or session.identity != payload.participant_identity
    ):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail={"code": "NOT_FOUND"})
    # Re-check every turn: logout, expiry, deactivation and role changes apply.
    user = await asyncio.to_thread(
        service.get_active_user, session.employee_id, session.auth_session_id
    )
    if user is None:
        store.end(session.session_id, session.employee_id)
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, detail={"code": "UNAUTHENTICATED"}
        )
    return session, user


@router.post("/agent/invoke", dependencies=[Depends(require_service_token)])
async def invoke_agent(payload: InvokeRequest) -> StreamingResponse:
    settings = get_backend_voice_settings()
    session, user = await resolve_session(payload)
    context = build_context_for_user(
        user, conversation_id=session.conversation_id, channel="voice"
    )
    queue: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()

    async def on_status_event(stage: str) -> None:
        queue.put_nowait(("status", {"stage": stage}))

    async def on_tool_event(tool: str, state: str) -> None:
        queue.put_nowait(("tool", {"tool": tool, "status": state}))

    async def run():
        try:
            with agent_runs.slot(user.employee_id):
                async with asyncio.timeout(settings.request_timeout_seconds):
                    return await run_agent(
                        payload.transcript,
                        context,
                        on_status_event=on_status_event,
                        on_tool_event=on_tool_event,
                    )
        except SessionAccessError:
            raise HTTPException(404, detail={"code": "NOT_FOUND"}) from None
        except TimeoutError:
            raise HTTPException(503, detail={"code": "UPSTREAM_UNAVAILABLE"}) from None

    async def body():
        turn = asyncio.create_task(run())
        try:
            while not turn.done() or not queue.empty():
                try:
                    name, event = await asyncio.wait_for(queue.get(), timeout=0.1)
                except TimeoutError:
                    continue
                yield _sse(name, event)
            result = await turn
            yield _sse(
                "final",
                {
                    "conversation_id": session.conversation_id,
                    "answer": result.answer,
                    "spoken_text": to_spoken_text(result.answer),
                    "citations": [
                        {
                            "citation_id": str(cid),
                            "document_id": c.document_id,
                            "document_title": c.document_title,
                            "section": c.section_path,
                            "version": c.version,
                        }
                        for cid, c in zip(
                            result.citation_ids, result.citations, strict=True
                        )
                    ],
                    "partial": result.partial,
                    "failed_sources": result.failed_sources,
                },
            )
        except Exception as exc:  # safe public envelope only
            yield _sse("error", _stream_error(exc))
        finally:
            # Worker disconnects on interruption: stop the graph run.
            if not turn.done():
                turn.cancel()
                await asyncio.gather(turn, return_exceptions=True)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


__all__ = ["router"]
