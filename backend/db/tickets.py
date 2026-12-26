"""Ticket persistence on DATABASE_URL. Every query is filtered by employee_id."""

from __future__ import annotations

from typing import Any

from sqlalchemy import text

from .connection import get_engine

_COLUMNS = "ticket_id, title, category, priority, status"

_LOCK = text("SELECT pg_advisory_xact_lock(hashtext(:key))")
_FIND_OPEN = text(
    f"SELECT {_COLUMNS} FROM tickets "
    "WHERE employee_id = :employee_id AND status = 'open' "
    "AND category = :category AND lower(title) = lower(:title) "
    "ORDER BY id LIMIT 1"
)
_INSERT = text(
    "INSERT INTO tickets (employee_id, title, description, category, priority) "
    "VALUES (:employee_id, :title, :description, :category, :priority) "
    f"RETURNING {_COLUMNS}"
)
_LIST_OPEN = text(
    f"SELECT {_COLUMNS} FROM tickets "
    "WHERE employee_id = :employee_id AND status = 'open' "
    "ORDER BY id DESC LIMIT 20"
)


def insert_ticket(
    employee_id: str,
    *,
    title: str,
    description: str,
    category: str,
    priority: str,
    engine: Any = None,
) -> tuple[dict, bool]:
    """Return (ticket, created). The transaction is committed before returning.

    The per-employee lock stops two concurrent confirmations from both inserting.
    """
    params = {
        "employee_id": employee_id,
        "title": title,
        "description": description,
        "category": category,
        "priority": priority,
    }
    with (engine or get_engine()).begin() as conn:
        conn.execute(_LOCK, {"key": f"ticket:{employee_id}"})
        row = conn.execute(_FIND_OPEN, params).mappings().first()
        created = row is None
        if created:
            row = conn.execute(_INSERT, params).mappings().one()
        ticket = dict(row)
    return ticket, created


def list_open_tickets(employee_id: str, *, engine: Any = None) -> list[dict]:
    with (engine or get_engine()).connect() as conn:
        rows = conn.execute(_LIST_OPEN, {"employee_id": employee_id}).mappings().all()
    return [dict(row) for row in rows]
