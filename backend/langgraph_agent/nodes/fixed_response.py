"""Predefined replies for terminal routes and router failure. No LLM calls."""

from __future__ import annotations

from ..greetings import small_talk_reply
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
VOICE_REJECT_MESSAGE = (
    "Sorry, that's not something I can help with. But I'm happy to answer HR or IT "
    "policy questions, or check your own records."
)
VOICE_CLARIFY_MESSAGE = (
    "Sure, I can help. Could you tell me a little more? Is it about a company "
    "policy, or your own records?"
)


def fixed_response(state: AgentState) -> dict:
    """Return the fixed reply for REJECT, CLARIFY or a failed router."""
    routes = state["routes"]
    voice = state.get("channel") == "voice"
    if not routes:  # controlled failure from the router
        message = UNAVAILABLE_MESSAGE
    elif routes == ["REJECT"]:
        message = VOICE_REJECT_MESSAGE if voice else REJECT_MESSAGE
    elif routes == ["CLARIFY"]:
        message = small_talk_reply(state.get("user_message", "")) or (
            VOICE_CLARIFY_MESSAGE if voice else CLARIFY_MESSAGE
        )
    else:
        raise ValueError("fixed_response received a functional route.")
    return {"response": message, "citations": [], "citation_ids": []}


__all__ = [
    "CLARIFY_MESSAGE",
    "REJECT_MESSAGE",
    "UNAVAILABLE_MESSAGE",
    "fixed_response",
]
