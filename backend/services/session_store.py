"""Bounded in-memory session context keyed by ``conversation_id``.

Single process only: not durable and not shared between instances. Use from one
asyncio event loop. Context helps resolve follow-ups; it is never trusted for
identity, authorization or evidence.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress
from typing import AsyncIterator, Callable

from langgraph_agent.models.schema import AgentContext

DEFAULT_MAX_MESSAGES = 12
DEFAULT_MAX_MESSAGE_CHARS = 1000
DEFAULT_TTL_SECONDS = 1800
DEFAULT_MAX_SESSIONS = 1000
DEFAULT_CLEANUP_INTERVAL_SECONDS = 60


class SessionAccessError(PermissionError):
    """The conversation belongs to another employee. Map to 404."""


def _env_int(name: str, default: int) -> int:
    value = int(os.getenv(name, "").strip() or default)
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")
    return value


class Session:
    def __init__(
        self, employee_id: str, role: str, max_messages: int, max_chars: int
    ) -> None:
        self.employee_id = employee_id
        self.role = role
        self.lock = asyncio.Lock()
        self.users = 0  # turns running or waiting
        self.closed = False
        self.last_used = 0.0
        self._max_messages = max_messages
        self._max_chars = max_chars
        self._messages: list[dict] = []
        self.ticket_draft: dict | None = None  # unconfirmed ticket, if any

    def set_ticket_draft(self, draft: dict | None) -> None:
        if not self.closed:
            self.ticket_draft = dict(draft) if draft else None

    def history(self) -> list[dict]:
        return [dict(message) for message in self._messages]

    def append(
        self, user_message: str, response: str, *, result: dict | None = None
    ) -> None:
        del result  # in-memory context stores only role and content
        if self.closed:  # ended while this turn was running
            return
        for role, content in (("user", user_message), ("assistant", response)):
            self._messages.append({"role": role, "content": content[: self._max_chars]})
        del self._messages[: -self._max_messages]

    def close(self) -> None:
        self.closed = True
        self._messages.clear()
        self.ticket_draft = None

    def reset(self, role: str) -> None:
        self.role = role
        self._messages.clear()
        self.ticket_draft = None


class SessionStore:
    def __init__(
        self,
        *,
        max_messages: int | None = None,
        max_message_chars: int | None = None,
        ttl_seconds: int | None = None,
        max_sessions: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_messages = max_messages or _env_int(
            "SESSION_MAX_MESSAGES", DEFAULT_MAX_MESSAGES
        )
        self._max_chars = max_message_chars or _env_int(
            "SESSION_MAX_MESSAGE_CHARS", DEFAULT_MAX_MESSAGE_CHARS
        )
        self._ttl = ttl_seconds or _env_int("SESSION_TTL_SECONDS", DEFAULT_TTL_SECONDS)
        self._max_sessions = max_sessions or _env_int(
            "SESSION_MAX_SESSIONS", DEFAULT_MAX_SESSIONS
        )
        self._clock = clock
        self._sessions: OrderedDict[str, Session] = OrderedDict()  # oldest first

    def _remove(self, key: str) -> None:
        self._sessions.pop(key).close()

    def cleanup(self) -> int:
        """Drop expired sessions, then the oldest idle ones over the cap."""
        before = len(self._sessions)
        now = self._clock()
        idle = [(key, s) for key, s in self._sessions.items() if not s.users]
        for key, session in idle:
            expired = now - session.last_used >= self._ttl
            if expired or len(self._sessions) > self._max_sessions:
                self._remove(key)
        return before - len(self._sessions)

    def _check_owner(self, session: Session, employee_id: str) -> None:
        if session.employee_id != employee_id:
            raise SessionAccessError("Conversation not found.")

    @asynccontextmanager
    async def turn(self, context: AgentContext) -> AsyncIterator[Session]:
        """Hold one conversation for a turn; turns on it run one at a time."""
        self.cleanup()  # an expired session must never be reused
        key = context.conversation_id
        session = self._sessions.get(key)
        if session is None:
            session = Session(
                context.employee_id, context.role, self._max_messages, self._max_chars
            )
            self._sessions[key] = session
        self._check_owner(session, context.employee_id)
        self._sessions.move_to_end(key)

        session.users += 1
        self.cleanup()  # enforce the cap, never dropping a session in use
        try:
            async with session.lock:
                if session.role != context.role:
                    session.reset(context.role)  # old answers may exceed new access
                yield session
        finally:
            session.users -= 1
            session.last_used = self._clock()

    def assert_owner(self, conversation_id: str, employee_id: str) -> None:
        """Raise SessionAccessError if a live conversation belongs to someone else."""
        self.cleanup()
        session = self._sessions.get(conversation_id)
        if session is not None:
            self._check_owner(session, employee_id)

    def clear(self, conversation_id: str, employee_id: str) -> None:
        """End a session (logout, delete, voice session end)."""
        session = self._sessions.get(conversation_id)
        if session is not None:
            self._check_owner(session, employee_id)
            self._remove(conversation_id)

    def clear_employee(self, employee_id: str) -> None:
        """End all of one employee's sessions (logout)."""
        for key, session in list(self._sessions.items()):
            if session.employee_id == employee_id:
                self._remove(key)

    def clear_all(self) -> None:
        for key in list(self._sessions):
            self._remove(key)

    async def _sweep(self, interval: float) -> None:
        while True:
            await asyncio.sleep(interval)
            self.cleanup()

    @asynccontextmanager
    async def lifecycle(self, interval: float | None = None) -> AsyncIterator[None]:
        """Sweep while the app runs; wipe on shutdown. Use in FastAPI lifespan."""
        interval = interval or _env_int(
            "SESSION_CLEANUP_INTERVAL_SECONDS", DEFAULT_CLEANUP_INTERVAL_SECONDS
        )
        task = asyncio.create_task(self._sweep(interval))
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            self.clear_all()


__all__ = ["Session", "SessionAccessError", "SessionStore"]
