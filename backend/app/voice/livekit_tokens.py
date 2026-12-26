"""LiveKit join tokens and room cleanup. Not the application JWT."""

from __future__ import annotations

import json
import logging
from datetime import timedelta

from livekit import api

from app.voice.session_store import VoiceSession
from app.voice.settings import BackendVoiceSettings

logger = logging.getLogger(__name__)


def create_join_token(session: VoiceSession, settings: BackendVoiceSettings) -> str:
    # Metadata is readable by the client: session_id only.
    dispatch = api.RoomAgentDispatch(
        agent_name=settings.agent_name,
        metadata=json.dumps({"session_id": session.session_id}),
    )
    return (
        api.AccessToken(settings.api_key, settings.api_secret)
        .with_identity(session.identity)
        .with_ttl(timedelta(seconds=settings.token_ttl_seconds))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=session.room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=False,
                can_publish_sources=["microphone"],
            )
        )
        .with_room_config(api.RoomConfiguration(agents=[dispatch]))
        .to_jwt()
    )


async def delete_room(room_name: str, settings: BackendVoiceSettings) -> None:
    """Best effort: a missing room is fine."""
    try:
        async with api.LiveKitAPI(
            settings.livekit_url, settings.api_key, settings.api_secret
        ) as client:
            await client.room.delete_room(api.DeleteRoomRequest(room=room_name))
    except Exception as exc:  # noqa: BLE001
        logger.info("Room delete skipped type=%s", type(exc).__name__)
