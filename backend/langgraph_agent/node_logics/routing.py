"""Intent routing node with application-side route-combination validation."""

import json
import logging
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from utils.config import get_router_fallback_llm, get_router_llm
from utils.timing import timed_stage

from utils.llm_errors import (
    MAX_LLM_ATTEMPTS,
    FailureKind,
    LLMCallError,
    invoke_llm_chain,
)
from ..events import emit_status
from ..greetings import small_talk_reply
from .ticket import confirmation_reply
from ..prompts import ROUTER_SYSTEM_PROMPT, ROUTER_USER_TEMPLATE
from ..models.schema import (
    InvalidRouteCombinationError,
    RouteDecision,
    validate_route_combination,
)
from ..models.states import AgentState

logger = logging.getLogger(__name__)

DEFAULT_MAX_ATTEMPTS = MAX_LLM_ATTEMPTS
# Empty routes means a system failure: no branch runs, and it stays distinct from
# a real CLARIFY decision.
CONTROLLED_FAILURE_ROUTES: list = []
CONTROLLED_FAILURE_REASON = "Router output failed validation."
UNAVAILABLE_REASON = "Router unavailable."


def _resolve_max_attempts(max_attempts: int | None = None) -> int:
    if max_attempts is not None:
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts < 1
        ):
            raise ValueError("max_attempts must be an integer >= 1.")
        return min(max_attempts, MAX_LLM_ATTEMPTS)
    raw = os.getenv("ROUTER_MAX_ATTEMPTS", "").strip()
    if not raw:
        return DEFAULT_MAX_ATTEMPTS
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("ROUTER_MAX_ATTEMPTS must be an integer.") from exc
    if value < 1:
        raise ValueError("ROUTER_MAX_ATTEMPTS must be at least 1.")
    return min(value, MAX_LLM_ATTEMPTS)


def _parse_decision(raw: object) -> RouteDecision:
    """Parse structured router output and re-validate its route combination."""
    if isinstance(raw, RouteDecision):
        decision = raw
    elif isinstance(raw, dict):
        decision = RouteDecision.model_validate(raw)
    else:
        raise InvalidRouteCombinationError(
            "Router output must be a RouteDecision."
        )

    routes = validate_route_combination(decision.routes)
    return RouteDecision(routes=routes, reason=decision.reason)


def intent_router(
    state: AgentState,
    *,
    max_attempts: int | None = None,
    config: RunnableConfig | None = None,
) -> dict:
    emit_status("understanding", config)
    draft = state.get("ticket_draft")
    awaiting = bool(draft and draft.get("awaiting_confirmation"))
    if draft:
        # A clear yes/no about a pending ticket needs no LLM. While details are
        # still being collected only "no"/"cancel" is meaningful.
        reply = confirmation_reply(state["user_message"])
        if reply is False or (awaiting and reply is True):
            return {"routes": ["TICKET"], "routing_reason": "Ticket confirmation."}
    if small_talk_reply(state["user_message"]):
        # Terminal route; fixed_response supplies the greeting.
        update = {"routes": ["CLARIFY"], "routing_reason": "Small talk."}
        if awaiting:
            update["ticket_draft"] = None
        return update
    builders = [
        (
            lambda build=build: build().with_structured_output(
                RouteDecision, method="json_schema"
            )
        )
        for build in (get_router_llm, get_router_fallback_llm)
    ]
    attempts = _resolve_max_attempts(max_attempts)

    user_text = ROUTER_USER_TEMPLATE.format(
        conversation_context=json.dumps(state["conversation_context"][-6:]),
        user_message=state["user_message"],
    )
    messages = [
        SystemMessage(ROUTER_SYSTEM_PROMPT),
        HumanMessage(user_text),
    ]

    try:
        with timed_stage("router_llm"):
            decision = invoke_llm_chain(
                builders,
                messages,
                parse=_parse_decision,
                attempts=attempts,
                label="Router",
            )
    except LLMCallError as exc:
        reason = (
            CONTROLLED_FAILURE_REASON
            if exc.kind is FailureKind.BAD_OUTPUT
            else UNAVAILABLE_REASON
        )
        return {
            "routes": list(CONTROLLED_FAILURE_ROUTES),
            "routing_reason": reason,
        }

    routes = decision.routes
    update = {"routes": routes, "routing_reason": decision.reason}
    if draft:
        if not awaiting and routes == ["CLARIFY"]:
            update["routes"] = ["TICKET"]  # likely an answer to our question
        elif routes != ["TICKET"]:
            update["ticket_draft"] = None  # the employee moved on
    return update


__all__ = [
    "CONTROLLED_FAILURE_REASON",
    "CONTROLLED_FAILURE_ROUTES",
    "DEFAULT_MAX_ATTEMPTS",
    "UNAVAILABLE_REASON",
    "intent_router",
]
