"""PostgreSQL persistence for text-chat conversations and messages.

All employee-facing reads are filtered by ``employee_id`` from the verified
session. A conversation turn holds a session-level advisory lock on a dedicated
connection so turns on one conversation are serialized across workers.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from .connection import get_direct_engine, get_engine

logger = logging.getLogger(__name__)

_LOCK = text("SELECT pg_advisory_lock(hashtextextended(:key, 0))")
_UNLOCK = text("SELECT pg_advisory_unlock(hashtextextended(:key, 0))")
_XACT_LOCK = text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))")

_GET_CONVERSATION = text(
    "SELECT conversation_id, employee_id, title, ticket_draft, created_at, updated_at "
    "FROM conversations WHERE conversation_id = :conversation_id"
)
_RECENT_MESSAGES = text(
    "SELECT role, content, citations, partial, failed_sources, created_at "
    "FROM messages WHERE conversation_id = :conversation_id "
    "ORDER BY id DESC LIMIT :limit"
)
_INSERT_CONVERSATION = text(
    "INSERT INTO conversations "
    "(conversation_id, employee_id, title, ticket_draft) "
    "VALUES (:conversation_id, :employee_id, :title, CAST(:ticket_draft AS jsonb))"
)
_UPDATE_CONVERSATION = text(
    "UPDATE conversations SET ticket_draft = CAST(:ticket_draft AS jsonb), "
    "updated_at = now() "
    "WHERE conversation_id = :conversation_id AND employee_id = :employee_id"
)
_INSERT_MESSAGE = text(
    "INSERT INTO messages "
    "(conversation_id, role, content, citations, partial, failed_sources) "
    "VALUES (:conversation_id, :role, :content, CAST(:citations AS jsonb), "
    ":partial, CAST(:failed_sources AS jsonb))"
)
_LIST_CONVERSATIONS = text(
    "SELECT conversation_id, title, created_at, updated_at "
    "FROM conversations WHERE employee_id = :employee_id "
    "ORDER BY updated_at DESC, conversation_id DESC LIMIT :limit"
)
_TRANSCRIPT_CONVERSATION = text(
    "SELECT conversation_id, title, created_at, updated_at "
    "FROM conversations "
    "WHERE conversation_id = :conversation_id AND employee_id = :employee_id"
)
_TRANSCRIPT_MESSAGES = text(
    "SELECT id, role, content, citations, partial, failed_sources, created_at "
    "FROM messages WHERE conversation_id = :conversation_id ORDER BY id ASC"
)
_RENAME_CONVERSATION = text(
    "UPDATE conversations SET title = :title, updated_at = now() "
    "WHERE conversation_id = :conversation_id AND employee_id = :employee_id "
    "RETURNING conversation_id, title, created_at, updated_at"
)
_DELETE_CONVERSATION = text(
    "DELETE FROM conversations "
    "WHERE conversation_id = :conversation_id AND employee_id = :employee_id "
    "RETURNING conversation_id"
)


def _lock_key(conversation_id: str) -> str:
    return f"conversation:{conversation_id}"


def _json_value(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return default
    return value


def _message_row(row: Any) -> dict:
    item = dict(row)
    item["citations"] = _json_value(item.get("citations"), [])
    item["failed_sources"] = _json_value(item.get("failed_sources"), [])
    item["partial"] = bool(item.get("partial"))
    return item


def _conversation_row(row: Any) -> dict:
    item = dict(row)
    if "ticket_draft" in item:
        item["ticket_draft"] = _json_value(item.get("ticket_draft"), None)
    return item


class PostgresConversationRepository:
    """Synchronous SQL operations; call from a worker thread on the event loop."""

    def __init__(self, engine: Any = None, lock_engine: Any = None) -> None:
        self._engine = engine
        # Keep the injected engine for tests/fakes; production uses the unpooled
        # Neon endpoint because session-level advisory locks need a pinned session.
        self._lock_engine = lock_engine if lock_engine is not None else engine

    @property
    def engine(self) -> Any:
        return self._engine or get_engine()

    @property
    def lock_engine(self) -> Any:
        return self._lock_engine or get_direct_engine()

    def acquire_lock(self, conversation_id: str) -> Any:
        conn = self.lock_engine.connect()
        try:
            conn.execute(_LOCK, {"key": _lock_key(conversation_id)})
            conn.commit()
            return conn
        except Exception:
            # Drop the connection so a backend with a session lock is not pooled.
            conn.invalidate()
            conn.close()
            raise

    def release_lock(self, conn: Any, conversation_id: str) -> None:
        released = False
        try:
            try:
                conn.execute(_UNLOCK, {"key": _lock_key(conversation_id)})
                conn.commit()
                released = True
            except SQLAlchemyError:
                logger.warning("Conversation lock release failed.")
                try:
                    conn.rollback()
                except SQLAlchemyError:
                    pass
        finally:
            if not released:
                try:
                    conn.invalidate()
                except SQLAlchemyError:
                    pass
            conn.close()

    def load_conversation(self, conn: Any, conversation_id: str) -> dict | None:
        row = conn.execute(
            _GET_CONVERSATION, {"conversation_id": conversation_id}
        ).mappings().first()
        conn.commit()
        return _conversation_row(row) if row is not None else None

    def load_recent_messages(
        self, conn: Any, conversation_id: str, limit: int
    ) -> list[dict]:
        rows = conn.execute(
            _RECENT_MESSAGES, {"conversation_id": conversation_id, "limit": limit}
        ).mappings().all()
        conn.commit()
        return [_message_row(row) for row in reversed(rows)]

    def persist_turn(
        self,
        conn: Any,
        *,
        conversation_id: str,
        employee_id: str,
        title: str | None,
        created: bool,
        ticket_draft: dict | None,
        messages: list[dict],
    ) -> None:
        draft_json = json.dumps(ticket_draft) if ticket_draft is not None else None
        with conn.begin():
            if created:
                conn.execute(
                    _INSERT_CONVERSATION,
                    {
                        "conversation_id": conversation_id,
                        "employee_id": employee_id,
                        "title": title or "New chat",
                        "ticket_draft": draft_json,
                    },
                )
            else:
                conn.execute(
                    _UPDATE_CONVERSATION,
                    {
                        "conversation_id": conversation_id,
                        "employee_id": employee_id,
                        "ticket_draft": draft_json,
                    },
                )
            for message in messages:
                conn.execute(
                    _INSERT_MESSAGE,
                    {
                        "conversation_id": conversation_id,
                        "role": message["role"],
                        "content": message["content"],
                        "citations": json.dumps(message.get("citations") or []),
                        "partial": bool(message.get("partial", False)),
                        "failed_sources": json.dumps(
                            message.get("failed_sources") or []
                        ),
                    },
                )

    def list_conversations(
        self, employee_id: str, limit: int = 50
    ) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                _LIST_CONVERSATIONS,
                {"employee_id": employee_id, "limit": limit},
            ).mappings().all()
        return [dict(row) for row in rows]

    def get_transcript(self, conversation_id: str, employee_id: str) -> dict | None:
        with self.engine.connect() as conn:
            conversation = conn.execute(
                _TRANSCRIPT_CONVERSATION,
                {"conversation_id": conversation_id, "employee_id": employee_id},
            ).mappings().first()
            if conversation is None:
                return None
            rows = conn.execute(
                _TRANSCRIPT_MESSAGES, {"conversation_id": conversation_id}
            ).mappings().all()
        return {
            "conversation": dict(conversation),
            "messages": [_message_row(row) for row in rows],
        }

    def rename_conversation(
        self, conversation_id: str, employee_id: str, title: str
    ) -> dict | None:
        with self.engine.begin() as conn:
            conn.execute(_XACT_LOCK, {"key": _lock_key(conversation_id)})
            row = conn.execute(
                _RENAME_CONVERSATION,
                {
                    "conversation_id": conversation_id,
                    "employee_id": employee_id,
                    "title": title,
                },
            ).mappings().first()
        return dict(row) if row is not None else None

    def delete_conversation(self, conversation_id: str, employee_id: str) -> bool:
        with self.engine.begin() as conn:
            conn.execute(_XACT_LOCK, {"key": _lock_key(conversation_id)})
            row = conn.execute(
                _DELETE_CONVERSATION,
                {"conversation_id": conversation_id, "employee_id": employee_id},
            ).first()
        return row is not None


__all__ = ["PostgresConversationRepository"]
