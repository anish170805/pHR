"""``ticket`` graph node: collect fields, confirm, then create. Replies are templates.

The draft lives on the Session and travels through ``ticket_draft``. Nothing is
created without a clear yes to a summary the employee was shown.
"""

import asyncio
import json
import logging
from typing import Any, Literal

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from utils.config import get_mcp_selection_fallback_llm, get_mcp_selection_llm
from utils.llm_errors import LLMCallError, invoke_llm_chain

from ..events import TOOL_EVENT
from ..models.states import AgentState
from ..node_logics.ticket import (
    CANCELLED_MESSAGE,
    DESCRIPTION_MAX,
    EXTRACTION_FAILED_MESSAGE,
    TICKETS_UNAVAILABLE_MESSAGE,
    TITLE_MAX,
    TOOL_NAME,
    Category,
    Priority,
    TicketInput,
    ask_message,
    clean_text,
    confirm_message,
    confirmation_reply,
    create_ticket,
    failure_message,
    open_tickets,
    result_message,
    tickets_message,
)
from ..prompts import TICKET_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)
CONTEXT_MESSAGES = 6
_DRAFT_FIELDS = ("title", "description", "category", "priority")


class TicketExtraction(BaseModel):
    """Structured fields proposed by the model. Holds no identity."""

    action: Literal["create", "list_tickets"] = "create"
    title: str | None = None
    description: str | None = None
    category: Category | None = None
    priority: Priority | None = None
    duplicate_ticket_id: str | None = None


def _extract(state: AgentState, draft: dict, tickets: list[dict]) -> TicketExtraction:
    builders = [
        (
            lambda build=build: build().with_structured_output(
                TicketExtraction, method="json_schema"
            )
        )
        for build in (get_mcp_selection_llm, get_mcp_selection_fallback_llm)
    ]
    # Only the employee's own words: assistant replies are not facts they gave.
    earlier = [
        item.get("content", "")
        for item in state["conversation_context"][-CONTEXT_MESSAGES:]
        if isinstance(item, dict) and item.get("role") == "user"
    ]
    payload = {
        "earlier_employee_messages": earlier,
        "current_draft": {name: draft.get(name) for name in _DRAFT_FIELDS},
        "open_tickets": [
            {key: item[key] for key in ("ticket_id", "title", "category")}
            for item in tickets
        ],
        "current_message": state["user_message"],
    }
    return invoke_llm_chain(
        builders,
        [SystemMessage(TICKET_EXTRACTION_PROMPT), HumanMessage(json.dumps(payload))],
        parse=TicketExtraction.model_validate,
        label="Ticket extraction",
    )


def _update(response: str, draft: dict | None, error: str | None = None) -> dict:
    return {
        "response": response,
        "citations": [],
        "citation_ids": [],
        "ticket_draft": draft,
        "response_error": error,
    }


async def _emit(status: str, config: RunnableConfig | None) -> None:
    if config is not None:
        await adispatch_custom_event(
            TOOL_EVENT, {"tool": TOOL_NAME, "status": status}, config=config
        )


async def _submit(
    state: AgentState, draft: dict, voice: bool, config: RunnableConfig | None
) -> dict:
    try:
        data = TicketInput(**{name: draft.get(name) for name in _DRAFT_FIELDS})
    except ValidationError:
        draft = {**draft, "awaiting_confirmation": False}
        return _update(ask_message(["title", "description"]), draft)

    await _emit("started", config)
    # Identity comes from trusted state only.
    result = await asyncio.to_thread(create_ticket, state["employee_id"], data)
    await _emit("completed" if result.success else "failed", config)
    if not result.success:
        return _update(failure_message(voice=voice), draft, "TICKET_FAILED")
    return _update(result_message(result), None)


async def ticket(state: AgentState, *, config: RunnableConfig = None) -> dict:
    voice = state.get("channel") == "voice"
    draft = state.get("ticket_draft") or {}
    reply = confirmation_reply(state["user_message"])

    if draft and reply is False:
        return _update(CANCELLED_MESSAGE, None)
    if draft.get("awaiting_confirmation") and reply is True:
        return await _submit(state, draft, voice, config)

    tickets = await asyncio.to_thread(open_tickets, state["employee_id"])
    try:
        found = await asyncio.to_thread(_extract, state, draft, tickets or [])
    except (LLMCallError, ValueError):  # ValueError: LLM not configured
        # A requested change may be lost, so require a new summary before "yes".
        kept = {**draft, "awaiting_confirmation": False} if draft else None
        return _update(EXTRACTION_FAILED_MESSAGE, kept, "TICKET_FAILED")
    if found.action == "list_tickets":
        response = (
            TICKETS_UNAVAILABLE_MESSAGE if tickets is None else tickets_message(tickets)
        )
        return _update(response, None)

    title = clean_text(found.title, TITLE_MAX) or draft.get("title")
    if title:
        title = " ".join(title.split())
    description = clean_text(found.description, DESCRIPTION_MAX) or draft.get("description")
    own_ids = {item["ticket_id"] for item in tickets}
    updated = {
        "title": title if title and len(title) >= 3 else None,
        "description": description if description and len(description) >= 10 else None,
        "category": found.category or draft.get("category"),
        "priority": found.priority or draft.get("priority") or "medium",
        "duplicate_of": found.duplicate_ticket_id
        if found.duplicate_ticket_id in own_ids
        else None,
        "awaiting_confirmation": False,
    }
    missing = [name for name in ("title", "description", "category") if not updated[name]]
    if missing:
        return _update(ask_message(missing), updated)
    updated["awaiting_confirmation"] = True
    return _update(confirm_message(updated, voice=voice), updated)


__all__ = ["TicketExtraction", "ticket"]
