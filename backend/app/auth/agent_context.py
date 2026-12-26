"""Build LangGraph context only from a database-verified application user."""

from langgraph_agent.models.context import build_agent_context

from app.auth.service import UserIdentity
from langgraph_agent.models.schema import Channel, AgentContext


def build_context_for_user(
    user: UserIdentity,
    *,
    conversation_id: str,
    channel: Channel,
) -> AgentContext:
    """Create graph identity from the authenticated user, never request fields."""
    return build_agent_context(
        employee_id=user.employee_id,
        role=user.role,
        conversation_id=conversation_id,
        channel=channel,
    )
