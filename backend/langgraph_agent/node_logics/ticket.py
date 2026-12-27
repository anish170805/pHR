"""Mock ``create_ticket`` tool, confirmation matching and fixed reply templates.

``employee_id`` is always a separate argument taken from trusted AgentState; it
is not part of the tool input, so neither the model nor the client can set it.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from db import tickets as tickets_db

logger = logging.getLogger(__name__)

TOOL_NAME = "create_ticket"
Category = Literal["HR", "IT"]
Priority = Literal["low", "medium", "high", "urgent"]
TITLE_MAX = 120
DESCRIPTION_MAX = 2000
CREATED_MESSAGE = "Ticket created."
EXISTS_MESSAGE = "An open ticket already exists."


class TicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(min_length=3, max_length=TITLE_MAX)
    description: str = Field(min_length=10, max_length=DESCRIPTION_MAX)
    category: Category
    priority: Priority


class TicketOutput(BaseModel):
    success: bool
    ticket_id: str | None
    status: str | None
    category: Category
    priority: Priority
    message: str


def create_ticket(employee_id: str, data: TicketInput) -> TicketOutput:
    """Create the ticket, or return the matching open one. Never raises on DB failure."""
    try:
        row, created = tickets_db.insert_ticket(employee_id, **data.model_dump())
    except Exception as exc:  # noqa: BLE001 - exception text is never exposed
        logger.warning("Ticket creation failed: %s", type(exc).__name__)
        return TicketOutput(
            success=False,
            ticket_id=None,
            status=None,
            category=data.category,
            priority=data.priority,
            message="The ticket could not be saved.",
        )
    return TicketOutput(
        success=True,
        ticket_id=row["ticket_id"],
        status=row["status"],
        category=row["category"],
        priority=row["priority"],
        message=CREATED_MESSAGE if created else EXISTS_MESSAGE,
    )


def open_tickets(employee_id: str) -> list[dict] | None:
    """The employee's own open tickets; ``None`` if they cannot be read."""
    try:
        return tickets_db.list_open_tickets(employee_id)
    except Exception as exc:  # noqa: BLE001 - details are never exposed
        logger.warning("Open ticket lookup failed: %s", type(exc).__name__)
        return None


def clean_text(value: str | None, limit: int) -> str | None:
    """Drop square brackets (output validation reads them as citations)."""
    if not value:
        return None
    return value.replace("[", "").replace("]", "").strip()[:limit].strip() or None


_YES = frozenset(
    {
        "yes", "yes please", "yeah", "yep", "yes submit", "yes submit it", "submit",
        "submit it", "confirm", "yes confirm", "go ahead", "yes go ahead",
    }
)
_NO = frozenset(
    {"no", "no thanks", "nope", "cancel", "cancel it", "no cancel", "dont submit", "do not submit"}
)


def confirmation_reply(message: str) -> bool | None:
    """True for a clear yes, False for a clear no, else None. Whole message only."""
    # Digits or non-English text may change the meaning: not a clear answer.
    if any(c.isdigit() or (c.isalpha() and not c.isascii()) for c in message):
        return None
    words = re.sub(r"[^a-z]+", " ", message.lower().replace("'", "").replace("’", ""))
    reply = " ".join(words.split())
    if reply in _YES:
        return True
    return False if reply in _NO else None


def _verb(voice: bool) -> str:
    return "say" if voice else "reply"


def ask_message(missing: list[str]) -> str:
    if "title" in missing and "description" in missing:
        return (
            "I can raise that ticket. What is the problem? "
            "Please give a short description of what is happening."
        )
    if "description" in missing:
        return "Please describe the problem in a sentence or two so the team can act on it."
    if "title" in missing:
        return "What should the ticket be about? Please give me a short title."
    return "Is this an HR issue or an IT issue?"


def confirm_message(draft: dict, *, voice: bool) -> str:
    lines = [
        f"Please confirm your ticket: {_verb(voice)} yes to submit or no to cancel, "
        "or tell me what to change."
    ]
    if draft.get("duplicate_of"):
        lines.append(
            f"This looks similar to your open ticket {draft['duplicate_of']}. "
            "Submitting may open a second one."
        )
    lines += [
        f"Title: {draft['title']}",
        f"Category: {draft['category']}",
        f"Priority: {draft['priority']}",
        f"Description: {draft['description']}",
    ]
    return "\n".join(lines)


def tickets_message(tickets: list[dict]) -> str:
    if not tickets:
        return "You have no open tickets."
    noun = "ticket" if len(tickets) == 1 else "tickets"
    lines = [f"You have {len(tickets)} open {noun}:"]
    for ticket in tickets:
        lines.append(
            f"{ticket['ticket_id']} - {ticket['title']} "
            f"(status: {ticket['status']}, category: {ticket['category']}, "
            f"priority: {ticket['priority']})"
        )
    return "\n".join(lines)


def result_message(result: TicketOutput) -> str:
    lead = (
        f"Your ticket {result.ticket_id} has been created."
        if result.message == CREATED_MESSAGE
        else f"You already have an open ticket with this title, {result.ticket_id}. "
        "I did not create another one."
    )
    return (
        f"{lead} Status: {result.status}. Category: {result.category}. "
        f"Priority: {result.priority}."
    )


def failure_message(*, voice: bool) -> str:
    return (
        "I couldn't submit your ticket, so please don't treat it as raised. "
        f"Your draft is saved; {_verb(voice)} yes to try again."
    )


CANCELLED_MESSAGE = "Okay, I have cancelled that ticket draft. Nothing was submitted."
EXTRACTION_FAILED_MESSAGE = (
    "I couldn't read the ticket details just now. Please tell me the problem again."
)
TICKETS_UNAVAILABLE_MESSAGE = (
    "I couldn't load your tickets right now. Please try again in a little while."
)
