"""In-memory voice sessions: the server-side room -> employee mapping."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from uuid import UUID, uuid4


@dataclass(frozen=True)
class VoiceSession:
    session_id: str
    employee_id: str
    auth_session_id: UUID
    conversation_id: str
    room_name: str
    identity: str
    expires_at: float


class VoiceSessionStore:
    """One active voice session per employee. Thread safe (sync routes use it)."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._sessions: dict[str, VoiceSession] = {}
        self._lock = threading.Lock()

    def create(
        self,
        *,
        employee_id: str,
        auth_session_id: UUID,
        conversation_id: str,
        ttl_seconds: int,
    ) -> tuple[VoiceSession, list[VoiceSession]]:
        """Return (new session, replaced sessions)."""
        session_id = uuid4().hex
        session = VoiceSession(
            session_id=session_id,
            employee_id=employee_id,
            auth_session_id=auth_session_id,
            conversation_id=conversation_id,
            room_name=f"phr-{session_id}",
            identity=f"{employee_id}-{session_id[:8]}",
            expires_at=self._clock() + ttl_seconds,
        )
        with self._lock:
            replaced = self._pop_employee(employee_id)
            self._sessions[session_id] = session
        return session, replaced

    def get(self, session_id: str) -> VoiceSession | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None and session.expires_at <= self._clock():
                del self._sessions[session_id]
                return None
            return session

    def end(self, session_id: str, employee_id: str) -> VoiceSession | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.employee_id != employee_id:
                return None
            return self._sessions.pop(session_id)

    def revoke_employee(self, employee_id: str) -> list[VoiceSession]:
        with self._lock:
            return self._pop_employee(employee_id)

    def _pop_employee(self, employee_id: str) -> list[VoiceSession]:
        keys = [k for k, s in self._sessions.items() if s.employee_id == employee_id]
        return [self._sessions.pop(k) for k in keys]


@lru_cache(maxsize=1)
def get_voice_session_store() -> VoiceSessionStore:
    return VoiceSessionStore()
