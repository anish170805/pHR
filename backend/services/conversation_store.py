"""Database-backed text-chat history.

Each turn loads a bounded recent transcript and the saved ticket draft, runs the
graph while holding a per-conversation database lock, then persists the visible
user/assistant pair and draft in one transaction. Voice keeps using the
in-memory ``SessionStore``.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, AsyncIterator

from app.security.pii import redact_pii
from db.conversations import PostgresConversationRepository
from langgraph_agent.models.schema import AgentContext
from services.session_store import (
    DEFAULT_MAX_MESSAGE_CHARS,
    DEFAULT_MAX_MESSAGES,
    SessionAccessError,
)

TITLE_MAX_CHARS = 80
DEFAULT_LIST_LIMIT = 50


def _env_int(name: str, default: int) -> int:
    value = int(os.getenv(name, "").strip() or default)
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")
    return value


def make_title(message: str) -> str:
    """Build a short sidebar title from the first user message."""
    normalized = " ".join(str(message).split())
    if not normalized:
        return "New chat"
    if len(normalized) <= TITLE_MAX_CHARS:
        return normalized
    return normalized[: TITLE_MAX_CHARS - 3].rstrip() + "..."


def _citation_dict(citation_id: Any, citation: Any) -> dict:
    if isinstance(citation, dict):
        return {
            "citation_id": str(citation_id),
            "document_id": str(citation.get("document_id", "")),
            "document_title": str(citation.get("document_title", "")),
            "section": str(
                citation.get("section_path", citation.get("section", ""))
            ),
            "version": str(citation.get("version", "")),
        }
    return {
        "citation_id": str(citation_id),
        "document_id": str(getattr(citation, "document_id", "")),
        "document_title": str(getattr(citation, "document_title", "")),
        "section": str(getattr(citation, "section_path", "")),
        "version": str(getattr(citation, "version", "")),
    }


def _stored_citations(result: dict) -> list[dict]:
    citation_ids = result.get("citation_ids") or []
    citations = result.get("citations") or []
    if len(citation_ids) != len(citations):
        return []
    return [
        _citation_dict(citation_id, citation)
        for citation_id, citation in zip(citation_ids, citations)
    ]


class ConversationSession:
    """Turn-local view of one persistent conversation."""

    def __init__(
        self,
        *,
        employee_id: str,
        conversation_id: str,
        history: list[dict],
        ticket_draft: dict | None,
        exists: bool,
    ) -> None:
        self.employee_id = employee_id
        self.conversation_id = conversation_id
        self._history = history
        self.ticket_draft = dict(ticket_draft) if ticket_draft else None
        self._exists = exists
        self._draft_touched = False
        self._messages: list[dict] = []

    def set_ticket_draft(self, draft: dict | None) -> None:
        self.ticket_draft = dict(draft) if draft else None
        self._draft_touched = True

    def history(self) -> list[dict]:
        return [dict(message) for message in self._history]

    def append(
        self, user_message: str, response: str, *, result: dict | None = None
    ) -> None:
        metadata = result or {}
        self._messages.append(
            {
                "role": "user",
                "content": str(user_message),
                "citations": [],
                "partial": False,
                "failed_sources": [],
            }
        )
        self._messages.append(
            {
                "role": "assistant",
                "content": redact_pii(str(response)),
                "citations": _stored_citations(metadata),
                "partial": bool(metadata.get("partial", False)),
                "failed_sources": [
                    str(source)
                    for source in (metadata.get("failed_sources") or [])
                ],
            }
        )

    @property
    def has_persistable_changes(self) -> bool:
        if self._messages:
            return True
        return self._exists and self._draft_touched

    @property
    def messages(self) -> list[dict]:
        return list(self._messages)


class ConversationStore:
    """Text chat store backed by a conversation repository."""

    def __init__(
        self,
        *,
        repo: Any = None,
        max_messages: int | None = None,
        max_message_chars: int | None = None,
    ) -> None:
        self._repo = repo or PostgresConversationRepository()
        self._max_messages = max_messages or _env_int(
            "SESSION_MAX_MESSAGES", DEFAULT_MAX_MESSAGES
        )
        self._max_chars = max_message_chars or _env_int(
            "SESSION_MAX_MESSAGE_CHARS", DEFAULT_MAX_MESSAGE_CHARS
        )

    @asynccontextmanager
    async def turn(self, context: AgentContext) -> AsyncIterator[ConversationSession]:
        conversation_id = context.conversation_id
        lock = await asyncio.to_thread(self._repo.acquire_lock, conversation_id)
        try:
            row = await asyncio.to_thread(
                self._repo.load_conversation, lock, conversation_id
            )
            if row is not None and row["employee_id"] != context.employee_id:
                raise SessionAccessError("Conversation not found.")
            history: list[dict] = []
            if row is not None:
                recent = await asyncio.to_thread(
                    self._repo.load_recent_messages,
                    lock,
                    conversation_id,
                    self._max_messages,
                )
                history = [
                    {
                        "role": message["role"],
                        "content": str(message["content"])[: self._max_chars],
                    }
                    for message in recent
                ]
            session = ConversationSession(
                employee_id=context.employee_id,
                conversation_id=conversation_id,
                history=history,
                ticket_draft=row.get("ticket_draft") if row is not None else None,
                exists=row is not None,
            )
            try:
                yield session
            except BaseException:
                raise
            else:
                if session.has_persistable_changes:
                    title = (
                        make_title(session.messages[0]["content"])
                        if row is None and session.messages
                        else None
                    )
                    await asyncio.to_thread(
                        self._repo.persist_turn,
                        lock,
                        conversation_id=conversation_id,
                        employee_id=context.employee_id,
                        title=title,
                        created=row is None,
                        ticket_draft=session.ticket_draft,
                        messages=session.messages,
                    )
        finally:
            await asyncio.to_thread(
                self._repo.release_lock, lock, conversation_id
            )

    async def list_for_employee(
        self, employee_id: str, limit: int = DEFAULT_LIST_LIMIT
    ) -> list[dict]:
        safe_limit = max(1, min(int(limit), 100))
        return await asyncio.to_thread(
            self._repo.list_conversations, employee_id, safe_limit
        )

    async def transcript(
        self, conversation_id: str, employee_id: str
    ) -> dict | None:
        return await asyncio.to_thread(
            self._repo.get_transcript, conversation_id, employee_id
        )

    async def rename(
        self, conversation_id: str, employee_id: str, title: str
    ) -> dict | None:
        return await asyncio.to_thread(
            self._repo.rename_conversation, conversation_id, employee_id, title
        )

    async def delete(self, conversation_id: str, employee_id: str) -> bool:
        return await asyncio.to_thread(
            self._repo.delete_conversation, conversation_id, employee_id
        )


@lru_cache(maxsize=1)
def get_conversation_store() -> ConversationStore:
    return ConversationStore()


__all__ = [
    "ConversationSession",
    "ConversationStore",
    "get_conversation_store",
    "make_title",
]
