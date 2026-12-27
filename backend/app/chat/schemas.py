"""Public request and response models for the chat API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.security.input_validation import AgentTurnRequest
from langgraph_agent.models.schema import FailedSource


class ChatRequest(AgentTurnRequest):
    """Chat input using the shared message and conversation validation rules.

    The inherited ``extra='forbid'`` contract rejects identity and any other
    unexpected fields. The shared validator enforces the configured maximum
    message length and the conversation ID format.
    """

    # A missing ID starts a new conversation; the API returns the generated ID.
    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )


class ChatCitation(BaseModel):
    """Public citation with a source ID matching its inline answer reference."""

    model_config = ConfigDict(extra="forbid")

    citation_id: str
    document_id: str
    document_title: str
    section: str
    version: str


class ChatResponse(BaseModel):
    """Public chat result returned to the caller."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    answer: str = Field(min_length=1)
    citations: list[ChatCitation] = Field(default_factory=list)
    partial: bool = False
    failed_sources: list[FailedSource] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    """Sidebar entry for one of the signed-in employee's chats."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversations: list[ConversationSummary] = Field(default_factory=list)


class ConversationMessage(BaseModel):
    """One persisted transcript message."""

    model_config = ConfigDict(extra="forbid")

    id: int
    role: Literal["user", "assistant"]
    content: str
    citations: list[ChatCitation] = Field(default_factory=list)
    partial: bool = False
    failed_sources: list[FailedSource] = Field(default_factory=list)
    created_at: datetime


class ConversationTranscript(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[ConversationMessage] = Field(default_factory=list)


class RenameConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=80)


__all__ = [
    "ChatCitation",
    "ChatRequest",
    "ChatResponse",
    "ConversationListResponse",
    "ConversationMessage",
    "ConversationSummary",
    "ConversationTranscript",
    "RenameConversationRequest",
]
