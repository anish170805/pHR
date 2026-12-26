"""Trusted-context normalization and AgentState construction.

The database and MCP server store roles lowercase (``employee``, ``hr``,
``it``, ``admin``) while the RAG layer, retrieved chunks, and Pydantic
contracts use canonical title-case roles (``Employee``, ``HR``, ``IT``,
``Admin``). Canonical roles and permission grants come from the central
application auth mapping; this module builds graph state without accepting
caller-supplied permissions.
"""

from __future__ import annotations

from typing import cast

from app.auth.permissions import canonical_role, permissions_for_role

try:  # Support both package imports and direct script execution.
    from .schema import AgentContext, Channel
    from .states import AgentState, Role
except ImportError:  # pragma: no cover - exercised when running as a script
    from schema import AgentContext, Channel  # type: ignore[no-redef]
    from states import AgentState, Role  # type: ignore[no-redef]


class ContextError(ValueError):
    """Raised when trusted context input is missing or invalid."""


def normalize_role(role: str) -> Role:
    """Return the canonical role for a trusted DB/auth role value.

    Accepts the lowercase DB values and canonical/mixed-case equivalents.
    Unknown or empty values raise ``ContextError``.
    """
    if not isinstance(role, str) or not role.strip():
        raise ContextError("A non-empty role is required.")
    canonical = canonical_role(role)
    if canonical is None:
        raise ContextError(
            f"Unrecognized role {role!r}; expected one of "
            "employee, hr, it, admin."
        )
    return cast(Role, canonical)


def _require_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContextError(f"{field_name} must be a non-empty string.")
    return value.strip()


def build_agent_context(
    *,
    employee_id: str,
    role: str,
    conversation_id: str,
    channel: Channel,
) -> AgentContext:
    """Construct the trusted ``AgentContext`` from authenticated request data.

    ``role`` may be the raw lowercase DB value; it is normalized here exactly
    once. Never pass roles or identities derived from the user message or LLM.
    """
    canonical = normalize_role(role)
    return AgentContext(
        employee_id=_require_text(employee_id, "employee_id"),
        role=canonical,
        permissions=list(permissions_for_role(canonical)),
        conversation_id=_require_text(conversation_id, "conversation_id"),
        channel=channel,
    )


def build_initial_state(
    context: AgentContext,
    user_message: str,
    conversation_context: list[dict] | None = None,
) -> AgentState:
    """Build the initial LangGraph state from trusted application context."""
    if not isinstance(user_message, str):
        raise ContextError("user_message must be a string.")
    if conversation_context is not None and not isinstance(conversation_context, list):
        raise ContextError("conversation_context must be a list of dictionaries.")

    trusted_role = normalize_role(context.role)
    state: AgentState = {
        "user_message": user_message,
        "conversation_id": context.conversation_id,
        "conversation_context": [
            dict(item) if isinstance(item, dict) else item
            for item in (conversation_context or [])
        ],
        "employee_id": context.employee_id,
        "role": trusted_role,
        "permissions": list(permissions_for_role(trusted_role)),
        "routes": [],
        "routing_reason": "",
        "retrieved_chunks": [],
        "rag_error": None,
        "tool_call": None,
        "mcp_result": None,
        "mcp_error": None,
        "response": "",
        "citations": [],
        "citation_ids": [],
        "partial": False,
        "failed_sources": [],
        "response_error": None,
        "execution_status": "pending",
        "validation_errors": [],
    }
    if context.channel == "voice":
        state["channel"] = "voice"
    return state


__all__ = [
    "ContextError",
    "build_agent_context",
    "build_initial_state",
    "normalize_role",
]
