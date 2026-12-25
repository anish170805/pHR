"""Trusted-context normalization and AgentState construction.

The database and MCP server store roles lowercase (``employee``, ``hr``,
``it``, ``admin``) while the RAG layer, retrieved chunks, and Pydantic
contracts use canonical title-case roles (``Employee``, ``HR``, ``IT``,
``Admin``). This module is the single place where that conversion happens:
callers normalize the DB role once while building the trusted context, and
nodes consume the canonical role without re-normalizing.
"""

from __future__ import annotations

from typing import Iterable

try:  # Support both package imports and direct script execution.
    from .schema import AgentContext, Channel
    from .states import AgentState, Role
except ImportError:  # pragma: no cover - exercised when running as a script
    from schema import AgentContext, Channel  # type: ignore[no-redef]
    from states import AgentState, Role  # type: ignore[no-redef]


_ROLE_ALIASES: dict[str, Role] = {
    "employee": "Employee",
    "hr": "HR",
    "it": "IT",
    "admin": "Admin",
}


class ContextError(ValueError):
    """Raised when trusted context input is missing or invalid."""


def normalize_role(role: str) -> Role:
    """Return the canonical role for a trusted DB/auth role value.

    Accepts the lowercase DB values and canonical/mixed-case equivalents.
    Unknown or empty values raise ``ContextError``.
    """
    if not isinstance(role, str) or not role.strip():
        raise ContextError("A non-empty role is required.")
    canonical = _ROLE_ALIASES.get(role.strip().lower())
    if canonical is None:
        raise ContextError(
            f"Unrecognized role {role!r}; expected one of "
            "employee, hr, it, admin."
        )
    return canonical


def _require_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContextError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _normalize_permissions(permissions: Iterable[str] | None) -> list[str]:
    if permissions is None:
        return []
    if isinstance(permissions, str):
        raise ContextError("permissions must be an iterable of strings, not a string.")
    normalized: list[str] = []
    for permission in permissions:
        if not isinstance(permission, str):
            raise ContextError("Every permission must be a string.")
        value = permission.strip()
        if value and value not in normalized:
            normalized.append(value)
    return normalized


def build_agent_context(
    *,
    employee_id: str,
    role: str,
    permissions: Iterable[str] | None,
    conversation_id: str,
    channel: Channel,
) -> AgentContext:
    """Construct the trusted ``AgentContext`` from authenticated request data.

    ``role`` may be the raw lowercase DB value; it is normalized here exactly
    once. Never pass roles or identities derived from the user message or LLM.
    """
    return AgentContext(
        employee_id=_require_text(employee_id, "employee_id"),
        role=normalize_role(role),
        permissions=_normalize_permissions(permissions),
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

    return {
        "user_message": user_message,
        "conversation_id": context.conversation_id,
        "conversation_context": [
            dict(item) if isinstance(item, dict) else item
            for item in (conversation_context or [])
        ],
        "employee_id": context.employee_id,
        "role": normalize_role(context.role),
        "permissions": list(context.permissions),
        "routes": [],
        "routing_reason": "",
        "retrieved_chunks": [],
        "rag_error": None,
        "tool_call": None,
        "mcp_result": None,
        "mcp_error": None,
        "response": "",
        "citations": [],
        "partial": False,
        "failed_sources": [],
        "response_error": None,
        "execution_status": "pending",
        "validation_errors": [],
    }


__all__ = [
    "ContextError",
    "build_agent_context",
    "build_initial_state",
    "normalize_role",
]
