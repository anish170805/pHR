"""Predefined replies for terminal routes and router failure. No LLM calls."""

from __future__ import annotations

from ..models.states import AgentState

REJECT_MESSAGE = (
    "Sorry, I can't help with that request. I can answer HR and IT policy "
    "questions and look up your own employee records."
)
CLARIFY_MESSAGE = (
    "Could you tell me a bit more? Please mention the topic, and whether you "
    "want the company policy or your own records."
)
UNAVAILABLE_MESSAGE = (
    "Something went wrong on our side. Please try again in a little while."
)


def fixed_response(state: AgentState) -> dict:
    """Return the fixed reply for REJECT, CLARIFY or a failed router."""
    routes = state["routes"]
    if not routes:  # controlled failure from the router
        message = UNAVAILABLE_MESSAGE
    elif routes == ["REJECT"]:
        message = REJECT_MESSAGE
    elif routes == ["CLARIFY"]:
        message = CLARIFY_MESSAGE
    else:
        raise ValueError("fixed_response received a functional route.")
    return {"response": message, "citations": [], "citation_ids": []}


__all__ = [
    "CLARIFY_MESSAGE",
    "REJECT_MESSAGE",
    "UNAVAILABLE_MESSAGE",
    "fixed_response",
]
