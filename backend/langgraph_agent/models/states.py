"""Shared LangGraph agent state."""

from typing import Literal, NotRequired, TypedDict

Role = Literal["Employee", "HR", "IT", "Admin"]
Route = Literal["RAG", "MCP", "REJECT", "CLARIFY", "TICKET"]


class AgentState(TypedDict):
    """Single shared state for the complete text/voice agent graph."""

    # Current request and temporary conversation context
    user_message: str
    conversation_id: str
    conversation_context: list[dict]
    channel: NotRequired[str]  # set for voice turns only
    ticket_draft: NotRequired[dict | None]  # pending ticket, kept on the session

    # Trusted identity context; supplied by the application
    employee_id: str
    role: Role
    permissions: list[str]

    # Intent routing
    routes: list[Route]
    routing_reason: str

    # RAG branch
    retrieved_chunks: list[dict]
    rag_error: str | None

    # MCP branch
    tool_call: dict | None
    mcp_result: dict | None
    mcp_error: str | None

    # Response generation
    response: str
    citations: list[dict]
    citation_ids: list[int]
    partial: bool
    failed_sources: list[Literal["RAG", "MCP"]]
    response_error: str | None

    # Output validation
    execution_status: str
    validation_errors: list[str]
