"""Shared input-to-output security pipeline for text and voice agent turns."""

from __future__ import annotations

from typing import Any, Protocol

from langgraph_agent.models.schema import AgentContext, AgentResponse, ExecutionMetadata
from utils.timing import timed_stage

from .input_validation import validate_agent_turn_request
from .nemo_injection import get_injection_guard
from .output_validation import validate_agent_response
from .pii import redact_pii
from .rate_limit import SlidingWindowRateLimiter, enforce_chat_rate_limit

INJECTION_REFUSAL = "I can’t help with requests to bypass safeguards or reveal protected instructions."


class InjectionGuard(Protocol):
    async def is_injection(self, message: str) -> bool: ...


async def secure_agent_turn(
    message: str,
    context: AgentContext,
    *,
    agent: Any = None,
    injection_guard: InjectionGuard | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> AgentResponse:
    """Validate, inspect, redact, invoke the agent, then validate its response.

    Both text and voice call the same function. Chat requests use the documented
    per-user 20/minute limit; voice session creation is limited at its API route.
    """
    request = validate_agent_turn_request(message, context.conversation_id)
    if context.channel == "text":
        enforce_chat_rate_limit(context.employee_id, limiter=rate_limiter)

    with timed_stage("injection_guard"):
        guard = injection_guard or get_injection_guard()
        blocked = await guard.is_injection(request.message)
    if blocked:
        return AgentResponse(
            answer=INJECTION_REFUSAL,
            metadata=ExecutionMetadata(route=["REJECT"]),
        )

    safe_message = redact_pii(request.message)
    if agent is None:
        from services.agent_service import _run_agent_core

        invoke = _run_agent_core
    else:
        invoke = agent
    response = await invoke(safe_message, context)
    return validate_agent_response(
        response,
        retrieved_citations=response.trusted_retrieved_citations,
    )


__all__ = ["INJECTION_REFUSAL", "secure_agent_turn"]
