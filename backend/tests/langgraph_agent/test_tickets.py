"""Ticket creation tests. Fake LLMs and a fake ticket table; no live services."""

from __future__ import annotations

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.security.rate_limit import SlidingWindowRateLimiter  # noqa: E402
from db import tickets as tickets_db  # noqa: E402
from langgraph_agent.graph import build_graph  # noqa: E402
from langgraph_agent.models.context import build_agent_context  # noqa: E402
from langgraph_agent.node_logics import routing  # noqa: E402
from langgraph_agent.node_logics.ticket import TicketInput, confirmation_reply  # noqa: E402
from langgraph_agent.nodes import ticket_node  # noqa: E402
from services.agent_service import run_agent  # noqa: E402
from services.session_store import SessionStore  # noqa: E402

IT_FIELDS = {
    "title": "Laptop screen is cracked",
    "description": "My laptop screen cracked and I cannot read it.",
    "category": "IT",
    "priority": "high",
}
HR_FIELDS = {
    "title": "Salary not credited",
    "description": "My salary for this month has not been credited.",
    "category": "HR",
    "priority": "urgent",
}


class _LLM:
    """Returns queued structured outputs for one role."""

    def __init__(self) -> None:
        self.outputs: list[dict] = []
        self.calls: list[list] = []

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.outputs.pop(0)


class _Table:
    """Stands in for db.tickets."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.fail = False
        self.fail_list = False

    def insert(self, employee_id, *, title, description, category, priority):
        if self.fail:
            raise RuntimeError("secret connection string")
        for row in self.list_open(employee_id):
            if (row["category"], row["title"].lower()) == (category, title.lower()):
                return row, False
        row = {
            "ticket_id": f"PHR-{1001 + len(self.rows)}",
            "employee_id": employee_id,
            "title": title,
            "description": description,
            "category": category,
            "priority": priority,
            "status": "open",
        }
        self.rows.append(row)
        return row, True

    def list_open(self, employee_id):
        if self.fail_list:
            raise RuntimeError("secret connection string")
        return [row for row in self.rows if row["employee_id"] == employee_id]


class _Guard:
    async def is_injection(self, message: str) -> bool:
        return False


class Chat:
    """Real graph and Agent Service; only LLMs and the table are faked."""

    def __init__(self, monkeypatch) -> None:
        self.router, self.extractor, self.table = _LLM(), _LLM(), _Table()
        for name in ("get_router_llm", "get_router_fallback_llm"):
            monkeypatch.setattr(routing, name, lambda: self.router)
        for name in ("get_mcp_selection_llm", "get_mcp_selection_fallback_llm"):
            monkeypatch.setattr(ticket_node, name, lambda: self.extractor)
        monkeypatch.setattr(tickets_db, "insert_ticket", self.table.insert)
        monkeypatch.setattr(tickets_db, "list_open_tickets", self.table.list_open)
        self.store = SessionStore(
            max_messages=12, max_message_chars=1000, ttl_seconds=600, max_sessions=10
        )
        self.graph = build_graph()
        self.events: list[tuple[str, str]] = []

    def say(
        self,
        message,
        *,
        route=None,
        fields=None,
        employee="E102",
        role="employee",
        conversation="c1",
        channel="text",
    ) -> str:
        if route:
            self.router.outputs.append({"routes": [route], "reason": "test"})
        if fields is not None:
            self.extractor.outputs.append(dict(fields))

        async def on_tool(tool, status):
            self.events.append((tool, status))

        context = build_agent_context(
            employee_id=employee, role=role, conversation_id=conversation, channel=channel
        )
        return asyncio.run(
            run_agent(
                message,
                context,
                store=self.store,
                graph=self.graph,
                injection_guard=_Guard(),
                rate_limiter=SlidingWindowRateLimiter(limit=1000),
                on_tool_event=on_tool,
            )
        ).answer

    def draft(self, conversation="c1"):
        return self.store._sessions[conversation].ticket_draft


@pytest.fixture
def chat(monkeypatch) -> Chat:
    return Chat(monkeypatch)


@pytest.mark.parametrize("fields", [IT_FIELDS, HR_FIELDS], ids=["it", "hr"])
def test_confirm_then_create_through_real_graph(chat, fields) -> None:
    summary = chat.say("Please raise a ticket", route="TICKET", fields=fields)
    assert "reply yes" in summary and fields["title"] in summary
    assert chat.table.rows == []
    reply = chat.say("Yes.")
    assert "PHR-1001" in reply and "Status: open" in reply
    row = chat.table.rows[0]
    assert (row["employee_id"], row["category"]) == ("E102", fields["category"])
    assert chat.events == [("create_ticket", "started"), ("create_ticket", "completed")]
    assert chat.draft() is None


@pytest.mark.parametrize("role", ["employee", "hr", "it", "admin"])
def test_every_role_creates_only_for_itself(chat, role) -> None:
    # Identity proposed by the model is ignored.
    chat.say(
        "Raise a ticket for E103",
        route="TICKET",
        fields={**IT_FIELDS, "employee_id": "E103"},
        role=role,
    )
    chat.say("yes", role=role)
    assert [row["employee_id"] for row in chat.table.rows] == ["E102"]


def test_ids_are_unique(chat) -> None:
    for fields in (IT_FIELDS, HR_FIELDS):
        chat.say("Raise a ticket", route="TICKET", fields=fields)
        chat.say("yes")
    assert [row["ticket_id"] for row in chat.table.rows] == ["PHR-1001", "PHR-1002"]


def test_missing_title_and_description_are_requested(chat) -> None:
    reply = chat.say("I want to raise a ticket", route="TICKET", fields={})
    assert "What is the problem" in reply
    reply = chat.say(
        "It is the laptop", route="CLARIFY", fields={"title": "Laptop issue", "category": "IT"}
    )
    assert "describe the problem" in reply
    reply = chat.say(
        "The screen flickers all day",
        route="CLARIFY",
        fields={"description": "The screen flickers all day"},
    )
    assert "Title: Laptop issue" in reply
    assert chat.table.rows == []


@pytest.mark.parametrize(
    "bad",
    [
        {"category": "Finance"},
        {"priority": "critical"},
        {"title": "ab"},
        {"description": "too short"},
        {"employee_id": "E103"},
    ],
)
def test_tool_input_is_strict(bad) -> None:
    with pytest.raises(ValidationError):
        TicketInput(**{**IT_FIELDS, **bad})


def test_brackets_removed_and_voice_wording(chat) -> None:
    fields = {**IT_FIELDS, "title": "Error [1] on laptop"}
    reply = chat.say("Raise a ticket", route="TICKET", fields=fields, channel="voice")
    assert "say yes" in reply and "Title: Error 1 on laptop" in reply


def test_database_failure_keeps_draft_and_retry_works(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    chat.table.fail = True
    reply = chat.say("yes")
    assert "couldn't submit" in reply and "PHR-" not in reply
    assert "has been created" not in reply and "secret" not in reply
    assert chat.events[-1] == ("create_ticket", "failed")
    assert chat.draft()["awaiting_confirmation"]
    chat.table.fail = False
    assert "PHR-1001" in chat.say("yes")


def test_no_cancels_without_creating(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    assert "cancelled" in chat.say("No thanks")
    assert chat.table.rows == [] and chat.draft() is None


def test_change_asks_again(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    reply = chat.say("make it urgent", route="TICKET", fields={"priority": "urgent"})
    assert "Priority: urgent" in reply and "reply yes" in reply
    assert chat.table.rows == []
    chat.say("yes")
    assert chat.table.rows[0]["priority"] == "urgent"


def test_unrelated_message_drops_confirmation(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    chat.say("Recommend a movie", route="REJECT")
    assert chat.draft() is None
    chat.say("yes", route="CLARIFY")
    assert chat.table.rows == []


def test_duplicate_follow_up(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    chat.say("yes")
    reply = chat.say(
        "The screen is still cracked",
        route="TICKET",
        fields={**IT_FIELDS, "duplicate_ticket_id": "PHR-1001"},
    )
    assert "similar to your open ticket PHR-1001" in reply
    reply = chat.say("yes")
    assert "already have an open ticket" in reply and len(chat.table.rows) == 1


def test_another_employees_ticket_is_never_visible(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    chat.say("yes")
    reply = chat.say(
        "Raise a ticket",
        route="TICKET",
        fields={**IT_FIELDS, "duplicate_ticket_id": "PHR-1001"},
        employee="E103",
        conversation="c2",
    )
    assert "PHR-1001" not in reply
    assert "PHR-1001" not in chat.extractor.calls[-1][1].content


def test_role_change_clears_draft(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    chat.say("yes", route="CLARIFY", role="hr")
    assert chat.table.rows == []


def test_list_tickets_shows_only_own_and_drops_draft(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    chat.say("yes")
    chat.table.rows.append(
        {
            "ticket_id": "PHR-2000",
            "employee_id": "E103",
            "title": "Another employee's issue",
            "description": "Not visible to E102 at all.",
            "category": "HR",
            "priority": "low",
            "status": "open",
        }
    )
    chat.say("Raise another ticket", route="TICKET", fields=HR_FIELDS)
    assert chat.draft() is not None

    reply = chat.say(
        "Show me the tickets I raised",
        route="TICKET",
        fields={"action": "list_tickets"},
    )

    assert chat.draft() is None
    assert "You have 1 open ticket:" in reply
    assert "PHR-1001" in reply and IT_FIELDS["title"] in reply
    assert "status: open, category: IT, priority: high" in reply
    assert "PHR-2000" not in reply and "Another employee" not in reply
    assert len(chat.table.rows) == 2

    chat.say("yes", route="CLARIFY")
    assert len(chat.table.rows) == 2


def test_list_tickets_when_none(chat) -> None:
    reply = chat.say(
        "What tickets do I have?", route="TICKET", fields={"action": "list_tickets"}
    )
    assert reply == "You have no open tickets."


def test_list_tickets_database_failure_drops_draft(chat) -> None:
    chat.say("Raise a ticket", route="TICKET", fields=IT_FIELDS)
    chat.table.fail_list = True
    reply = chat.say(
        "Show my tickets", route="TICKET", fields={"action": "list_tickets"}
    )
    assert "couldn't load your tickets" in reply and "secret" not in reply
    assert chat.draft() is None


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("yes", True),
        ("Yes, please.", True),
        ("cancel", False),
        ("don't submit", False),
        ("yes but make it urgent", None),
        ("no, change the title", None),
        ("yes 2", None),
        ("yes नहीं", None),
    ],
)
def test_confirmation_matching_is_strict(message, expected) -> None:
    assert confirmation_reply(message) is expected


class _Result:
    def __init__(self, row) -> None:
        self.row = row

    def mappings(self):
        return self

    def first(self):
        return self.row

    def one(self):
        return self.row

    def all(self):
        return []


class _Engine:
    def __init__(self) -> None:
        self.statements: list[tuple[str, dict]] = []
        self.committed = False

    def execute(self, statement, params):
        sql = str(statement)
        self.statements.append((sql, params))
        row = {"ticket_id": "PHR-1001"} if sql.startswith("INSERT") else None
        return _Result(row)

    @contextmanager
    def begin(self):
        yield self
        self.committed = True

    @contextmanager
    def connect(self):
        yield self


def test_insert_locks_then_checks_then_inserts_and_commits() -> None:
    engine = _Engine()
    _, created = tickets_db.insert_ticket("E102", **IT_FIELDS, engine=engine)
    lock, find, insert = [sql for sql, _ in engine.statements]
    assert "pg_advisory_xact_lock" in lock
    assert "employee_id = :employee_id" in find
    assert insert.startswith("INSERT INTO tickets")
    assert created and engine.committed


def test_list_is_filtered_by_employee() -> None:
    engine = _Engine()
    tickets_db.list_open_tickets("E102", engine=engine)
    sql, params = engine.statements[0]
    assert "WHERE employee_id = :employee_id" in sql
    assert params == {"employee_id": "E102"}
