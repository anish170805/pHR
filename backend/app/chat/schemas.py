"""Public request and response models for the chat API."""

from __future__ import annotations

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


__all__ = ["ChatCitation", "ChatRequest", "ChatResponse"]
