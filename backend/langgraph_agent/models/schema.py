"""Pydantic contracts for routing, retrieval, MCP, and agent responses."""

from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel, Field, field_validator

try:  # Support both package imports and direct script execution.
    from .states import Role, Route
except ImportError:  # pragma: no cover - exercised when running as a script
    from backend.langgraph_agent.models.states import Role, Route  # type: ignore[no-redef]

Channel = Literal["text", "voice"]
FailedSource = Literal["RAG", "MCP"]

VALID_ROUTE_COMBINATIONS: frozenset[frozenset[Route]] = frozenset(
    {
        frozenset({"RAG"}),
        frozenset({"MCP"}),
        frozenset({"RAG", "MCP"}),
        frozenset({"REJECT"}),
        frozenset({"CLARIFY"}),
        frozenset({"TICKET"}),
    }
)


class InvalidRouteCombinationError(ValueError):
    """Raised when a router output is not an allowed route combination."""


def validate_route_combination(routes: Sequence[Route]) -> list[Route]:
    """Validate and return the route combination selected by the router.

    Application-side validation runs after the structured router output is
    parsed. A terminal route (``REJECT``/``CLARIFY``) or ``TICKET`` must not be
    combined with another route.
    """
    normalized = list(routes)
    if not normalized:
        raise InvalidRouteCombinationError("routes must not be empty")
    if len(set(normalized)) != len(normalized):
        raise InvalidRouteCombinationError("routes must not contain duplicates")

    if frozenset(normalized) not in VALID_ROUTE_COMBINATIONS:
        raise InvalidRouteCombinationError(
            "routes must be one of [RAG], [MCP], [RAG, MCP], [REJECT], [CLARIFY] or [TICKET]"
        )
    return normalized


class RouteDecision(BaseModel):
    """Structured router output; valid combinations are enforced in code."""

    routes: list[Route]
    reason: str

    @field_validator("routes")
    @classmethod
    def validate_routes(cls, routes: list[Route]) -> list[Route]:
        return validate_route_combination(routes)


class AgentContext(BaseModel):
    """Trusted caller context; built by FastAPI only."""

    employee_id: str
    role: Role
    permissions: list[str]
    conversation_id: str
    channel: Channel


class Citation(BaseModel):
    """Citation resolved by the backend from Weaviate properties."""

    document_title: str
    document_id: str
    section_path: str
    version: str


class RetrievedChunk(BaseModel):
    """Authorized policy chunk with trusted metadata and retrieval score."""

    chunk_id: str
    document_id: str
    document_title: str
    department: str
    category: str
    section: str
    section_path: str
    source_file: str
    version: str
    effective_date: str
    last_reviewed: str
    status: str
    chunk_index: int
    content_hash: str
    allowed_roles: list[str]
    text: str
    score: float | None = None


class RetrievalResult(BaseModel):
    """Outcome of the RAG branch."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    sufficient: bool
    citations: list[Citation] = Field(default_factory=list)


class McpResult(BaseModel):
    """Outcome of one restricted MCP tool call."""

    tool: str
    ok: bool
    data: dict | None = None
    error_code: str | None = None


class ExecutionMetadata(BaseModel):
    """Internal execution details, not exposed to the user."""

    route: list[Route] = Field(default_factory=list)
    timings: dict[str, float] = Field(default_factory=dict)
    fallback_used: bool = False


class AgentResponse(BaseModel):
    """Final agent response returned by the Agent Service."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    citation_ids: list[int] = Field(default_factory=list, exclude=True, repr=False)
    trusted_retrieved_citations: list[Citation] = Field(
        default_factory=list,
        exclude=True,
        repr=False,
    )
    partial: bool = False
    failed_sources: list[FailedSource] = Field(default_factory=list)
    metadata: ExecutionMetadata = Field(default_factory=ExecutionMetadata)


__all__ = [
    "AgentContext",
    "AgentResponse",
    "Channel",
    "Citation",
    "ExecutionMetadata",
    "FailedSource",
    "InvalidRouteCombinationError",
    "McpResult",
    "RetrievalResult",
    "RetrievedChunk",
    "Role",
    "Route",
    "RouteDecision",
    "VALID_ROUTE_COMBINATIONS",
    "validate_route_combination",
]
