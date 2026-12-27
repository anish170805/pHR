"""Persistent text-chat history tests with a fake conversation repository."""

from __future__ import annotations

import asyncio
import copy
import importlib
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.auth import routes as auth_routes  # noqa: E402
from app.auth import service as auth_service  # noqa: E402
from app.auth.rate_limit import LoginRateLimiter  # noqa: E402
from app.main import app  # noqa: E402
from app.security import rate_limit as security_rate_limit  # noqa: E402
from app.security.rate_limit import SlidingWindowRateLimiter  # noqa: E402
from langgraph_agent.models.context import build_agent_context  # noqa: E402
from services import agent_service  # noqa: E402
from services.conversation_store import ConversationStore  # noqa: E402
from services.session_store import SessionAccessError, SessionStore  # noqa: E402
from tests.chat.test_chat_integration import (  # noqa: E402
    ORIGIN,
    FakeAuthService,
    GraphHarness,
    _login,
    _policy_chunk,
)

conversations_routes = importlib.import_module("app.chat.conversations")


class FakeConversationRepository:
    """In-memory stand-in for PostgreSQL conversation tables."""

    def __init__(self) -> None:
        self.conversations: dict[str, dict] = {}
        self.messages: list[dict] = []
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._next_message_id = 1
        self._clock = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def _now(self) -> datetime:
        self._clock += timedelta(seconds=1)
        return self._clock

    def _lock_for(self, conversation_id: str) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(conversation_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[conversation_id] = lock
            return lock

    def acquire_lock(self, conversation_id: str):
        lock = self._lock_for(conversation_id)
        lock.acquire()
        return lock

    def release_lock(self, lock, conversation_id: str) -> None:
        del conversation_id
        lock.release()

    def load_conversation(self, conn, conversation_id: str) -> dict | None:
        del conn
        row = self.conversations.get(conversation_id)
        return copy.deepcopy(row) if row is not None else None

    def load_recent_messages(self, conn, conversation_id: str, limit: int) -> list[dict]:
        del conn
        rows = [
            copy.deepcopy(message)
            for message in self.messages
            if message["conversation_id"] == conversation_id
        ]
        return rows[-limit:]

    def persist_turn(
        self,
        conn,
        *,
        conversation_id: str,
        employee_id: str,
        title: str | None,
        created: bool,
        ticket_draft: dict | None,
        messages: list[dict],
    ) -> None:
        del conn
        now = self._now()
        if created:
            if conversation_id in self.conversations:
                raise AssertionError("conversation already exists")
            self.conversations[conversation_id] = {
                "conversation_id": conversation_id,
                "employee_id": employee_id,
                "title": title or "New chat",
                "ticket_draft": copy.deepcopy(ticket_draft),
                "created_at": now,
                "updated_at": now,
            }
        else:
            conversation = self.conversations[conversation_id]
            if conversation["employee_id"] != employee_id:
                raise AssertionError("owner mismatch")
            conversation["ticket_draft"] = copy.deepcopy(ticket_draft)
            conversation["updated_at"] = now
        for message in messages:
            self.messages.append(
                {
                    "id": self._next_message_id,
                    "conversation_id": conversation_id,
                    "role": message["role"],
                    "content": message["content"],
                    "citations": copy.deepcopy(message.get("citations") or []),
                    "partial": bool(message.get("partial", False)),
                    "failed_sources": list(message.get("failed_sources") or []),
                    "created_at": now,
                }
            )
            self._next_message_id += 1

    def list_conversations(self, employee_id: str, limit: int = 50) -> list[dict]:
        rows = [
            {
                "conversation_id": row["conversation_id"],
                "title": row["title"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in self.conversations.values()
            if row["employee_id"] == employee_id
        ]
        rows.sort(
            key=lambda row: (row["updated_at"], row["conversation_id"]), reverse=True
        )
        return rows[:limit]

    def get_transcript(self, conversation_id: str, employee_id: str) -> dict | None:
        conversation = self.conversations.get(conversation_id)
        if conversation is None or conversation["employee_id"] != employee_id:
            return None
        messages = [
            copy.deepcopy(message)
            for message in self.messages
            if message["conversation_id"] == conversation_id
        ]
        return {
            "conversation": {
                "conversation_id": conversation["conversation_id"],
                "title": conversation["title"],
                "created_at": conversation["created_at"],
                "updated_at": conversation["updated_at"],
            },
            "messages": messages,
        }

    def rename_conversation(
        self, conversation_id: str, employee_id: str, title: str
    ) -> dict | None:
        lock = self.acquire_lock(conversation_id)
        try:
            conversation = self.conversations.get(conversation_id)
            if conversation is None or conversation["employee_id"] != employee_id:
                return None
            conversation["title"] = title
            conversation["updated_at"] = self._now()
            return {
                "conversation_id": conversation["conversation_id"],
                "title": conversation["title"],
                "created_at": conversation["created_at"],
                "updated_at": conversation["updated_at"],
            }
        finally:
            self.release_lock(lock, conversation_id)

    def delete_conversation(self, conversation_id: str, employee_id: str) -> bool:
        lock = self.acquire_lock(conversation_id)
        try:
            conversation = self.conversations.get(conversation_id)
            if conversation is None or conversation["employee_id"] != employee_id:
                return False
            del self.conversations[conversation_id]
            self.messages = [
                message
                for message in self.messages
                if message["conversation_id"] != conversation_id
            ]
            return True
        finally:
            self.release_lock(lock, conversation_id)


class _Graph:
    def __init__(
        self,
        *,
        answer: str | None = None,
        partial: bool = False,
        failed_sources: list[str] | None = None,
        ticket_mode: bool = False,
    ) -> None:
        self.answer = answer
        self.partial = partial
        self.failed_sources = list(failed_sources or [])
        self.ticket_mode = ticket_mode
        self.seen: list[list[dict]] = []
        self.seen_drafts: list[dict | None] = []

    async def ainvoke(self, state):
        self.seen.append([dict(item) for item in state["conversation_context"]])
        self.seen_drafts.append(copy.deepcopy(state.get("ticket_draft")))
        await asyncio.sleep(0.01)
        result = {
            **state,
            "routes": ["TICKET"] if self.ticket_mode else ["RAG"],
            "response": self.answer
            if self.answer is not None
            else f"re: {state['user_message']}",
            "response_error": None,
            "partial": self.partial,
            "failed_sources": self.failed_sources,
        }
        if self.ticket_mode:
            if state["user_message"] == "start draft":
                result["ticket_draft"] = {
                    "title": "Broken laptop",
                    "description": "My laptop screen is cracked.",
                    "category": "IT",
                    "priority": "high",
                    "awaiting_confirmation": True,
                }
                result["response"] = "Please confirm."
            elif state["user_message"] == "list tickets":
                result["ticket_draft"] = None
                result["response"] = "You have no open tickets."
            else:
                result["response"] = "Done."
        return result


def _ctx(employee_id: str = "E102", conversation_id: str = "c1"):
    return build_agent_context(
        employee_id=employee_id,
        role="employee",
        conversation_id=conversation_id,
        channel="text",
    )


def _run(store, graph, message: str, *, employee_id: str = "E102"):
    async def scenario():
        return await agent_service.run_agent(
            message,
            _ctx(employee_id, "c1"),
            store=store,
            graph=graph,
        )

    return asyncio.run(scenario())


def test_history_and_context_survive_restart_and_store_metadata() -> None:
    repo = FakeConversationRepository()
    first_store = ConversationStore(
        repo=repo, max_messages=2, max_message_chars=1000
    )
    graph = _Graph(partial=True, failed_sources=["MCP"])
    _run(first_store, graph, "first question")
    _run(first_store, graph, "second question")

    # A fresh store instance simulates restarting the API process.
    second_store = ConversationStore(
        repo=repo, max_messages=2, max_message_chars=1000
    )
    _run(second_store, graph, "third question")

    assert graph.seen[0] == []
    assert graph.seen[1] == [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "re: first question"},
    ]
    assert [item["content"] for item in graph.seen[2]] == [
        "second question",
        "re: second question",
    ]

    listed = asyncio.run(second_store.list_for_employee("E102"))
    assert len(listed) == 1
    assert listed[0]["conversation_id"] == "c1"
    assert listed[0]["title"] == "first question"

    transcript = asyncio.run(second_store.transcript("c1", "E102"))
    assert transcript is not None
    assert [message["role"] for message in transcript["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assistant = transcript["messages"][1]
    assert assistant["partial"] is True
    assert assistant["failed_sources"] == ["MCP"]


def test_stored_assistant_output_is_redacted() -> None:
    repo = FakeConversationRepository()
    store = ConversationStore(repo=repo)
    graph = _Graph(answer="Contact jane.doe@example.com for help.")
    response = _run(store, graph, "what is the email?")
    assert "jane.doe@example.com" not in response.answer
    transcript = asyncio.run(store.transcript("c1", "E102"))
    assert transcript is not None
    assert "jane.doe@example.com" not in transcript["messages"][1]["content"]
    assert "[REDACTED_EMAIL]" in transcript["messages"][1]["content"]


def test_conversation_is_owner_only() -> None:
    repo = FakeConversationRepository()
    store = ConversationStore(repo=repo)
    graph = _Graph()
    _run(store, graph, "my message")

    with pytest.raises(SessionAccessError):
        _run(store, graph, "intrusion", employee_id="E103")
    assert len(graph.seen) == 1
    assert asyncio.run(store.list_for_employee("E103")) == []
    assert asyncio.run(store.transcript("c1", "E103")) is None
    assert asyncio.run(store.rename("c1", "E103", "hijack")) is None
    assert asyncio.run(store.delete("c1", "E103")) is False
    transcript = asyncio.run(store.transcript("c1", "E102"))
    assert transcript is not None and len(transcript["messages"]) == 2


def test_ticket_draft_persists_and_listing_drops_it() -> None:
    repo = FakeConversationRepository()
    store = ConversationStore(repo=repo)
    graph = _Graph(ticket_mode=True)
    _run(store, graph, "start draft")
    assert repo.conversations["c1"]["ticket_draft"]["title"] == "Broken laptop"

    restarted = ConversationStore(repo=repo)
    _run(restarted, graph, "keep going")
    assert graph.seen_drafts[1]["title"] == "Broken laptop"

    _run(restarted, graph, "list tickets")
    assert repo.conversations["c1"]["ticket_draft"] is None

    _run(restarted, graph, "yes")
    assert graph.seen_drafts[3] is None


def test_concurrent_turns_on_one_conversation_are_serialized() -> None:
    repo = FakeConversationRepository()
    store = ConversationStore(repo=repo)
    graph = _Graph()

    async def both():
        await asyncio.gather(
            agent_service.run_agent("one", _ctx(), store=store, graph=graph),
            agent_service.run_agent("two", _ctx(), store=store, graph=graph),
        )

    asyncio.run(both())
    assert len(repo.messages) == 4
    assert any(
        [item["content"] for item in seen] == ["one", "re: one"]
        or [item["content"] for item in seen] == ["two", "re: two"]
        for seen in graph.seen
    )
    assert sorted(item["content"] for item in repo.messages) == [
        "one",
        "re: one",
        "re: two",
        "two",
    ]


@pytest.fixture(autouse=True)
def _fresh_rate_limiter(monkeypatch):
    monkeypatch.setattr(
        security_rate_limit,
        "chat_rate_limiter",
        SlidingWindowRateLimiter(limit=1000, window_seconds=60),
    )


def _persistent_api(monkeypatch):
    repo = FakeConversationRepository()
    store = ConversationStore(repo=repo)
    session_store = SessionStore(ttl_seconds=60, max_sessions=100)
    monkeypatch.setattr(agent_service, "get_conversation_store", lambda: store)
    monkeypatch.setattr(agent_service, "get_session_store", lambda: session_store)
    monkeypatch.setattr(conversations_routes, "get_conversation_store", lambda: store)
    monkeypatch.setattr(
        importlib.import_module("app.main"), "get_session_store", lambda: session_store
    )
    monkeypatch.setattr(auth_routes, "get_session_store", lambda: session_store)
    fake_auth = FakeAuthService()
    monkeypatch.setattr(auth_routes, "login_rate_limiter", LoginRateLimiter())
    monkeypatch.setattr(
        auth_service, "authenticate_login", fake_auth.authenticate_login
    )
    monkeypatch.setattr(auth_service, "get_active_user", fake_auth.get_active_user)
    monkeypatch.setattr(auth_service, "revoke_session", fake_auth.revoke_session)
    harness = GraphHarness(monkeypatch).install(
        decisions=[
            {"routes": ["RAG"], "reason": "policy information need"},
            {"routes": ["RAG"], "reason": "follow-up policy question"},
        ],
        rewrite="How do I request annual leave?",
        rag_chunks=[_policy_chunk()],
        answers=[
            {"answer": "Employees receive 20 days of annual leave [1].", "used_sources": [1]},
            {"answer": "Use the HR portal to request leave [1].", "used_sources": [1]},
        ],
    )
    return repo, store, harness


def _chat(client, message: str, conversation_id: str | None = None):
    payload = {"message": message}
    if conversation_id is not None:
        payload["conversation_id"] = conversation_id
    return client.post(
        "/chat",
        headers={
            "Origin": ORIGIN,
            "X-CSRF-Token": client.cookies.get("phr_csrf") or "",
        },
        json=payload,
    )


def _auth_headers(client, extra: dict | None = None) -> dict:
    headers = {
        "Origin": ORIGIN,
        "X-CSRF-Token": client.cookies.get("phr_csrf") or "",
    }
    if extra:
        headers.update(extra)
    return headers


def test_http_sidebar_transcript_continuation_and_ownership(monkeypatch) -> None:
    repo, _store, harness = _persistent_api(monkeypatch)

    with TestClient(app) as owner, TestClient(app) as other:
        assert _login(owner).status_code == 200
        first = _chat(owner, "How many annual leave days do employees get?")
        assert first.status_code == 200
        conversation_id = first.json()["conversation_id"]
        assert conversation_id and len(conversation_id) <= 128

        sidebar = owner.get("/conversations")
        assert sidebar.status_code == 200
        conversations = sidebar.json()["conversations"]
        assert len(conversations) == 1
        assert conversations[0]["conversation_id"] == conversation_id
        assert conversations[0]["title"] == "How many annual leave days do employees get?"

        # Continue the same conversation after a new store instance (restart).
        restarted = ConversationStore(repo=repo)
        monkeypatch.setattr(conversations_routes, "get_conversation_store", lambda: restarted)
        follow_up = _chat(owner, "How do I request it?", conversation_id)
        assert follow_up.status_code == 200
        assert follow_up.json()["conversation_id"] == conversation_id
        assert harness.rag_states[1]["conversation_context"] == [
            {"role": "user", "content": "How many annual leave days do employees get?"},
            {
                "role": "assistant",
                "content": "Employees receive 20 days of annual leave [1].",
            },
        ]

        transcript = owner.get(f"/conversations/{conversation_id}/messages")
        assert transcript.status_code == 200
        payload = transcript.json()
        assert payload["conversation_id"] == conversation_id
        assert [m["role"] for m in payload["messages"]] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert payload["messages"][1]["citations"][0]["citation_id"] == "1"
        assert payload["messages"][1]["citations"][0]["section"] == (
            "Leave Policy > Annual Leave"
        )

        assert _login(other, "E103").status_code == 200
        assert other.get("/conversations").json()["conversations"] == []
        assert other.get(f"/conversations/{conversation_id}/messages").status_code == 404
        assert _chat(other, "hello", conversation_id).status_code == 404
        assert (
            other.patch(
                f"/conversations/{conversation_id}",
                headers=_auth_headers(other),
                json={"title": "stolen"},
            ).status_code
            == 404
        )
        assert (
            other.delete(
                f"/conversations/{conversation_id}",
                headers=_auth_headers(other),
            ).status_code
            == 404
        )

        # Owner mutations require Origin + CSRF, then rename and delete work.
        assert owner.patch(
            f"/conversations/{conversation_id}", json={"title": "Leave questions"}
        ).status_code == 403
        rename = owner.patch(
            f"/conversations/{conversation_id}",
            headers=_auth_headers(owner),
            json={"title": "Leave questions"},
        )
        assert rename.status_code == 200
        assert rename.json()["title"] == "Leave questions"
        assert owner.delete(
            f"/conversations/{conversation_id}", headers=_auth_headers(owner)
        ).status_code == 204
        assert owner.get(f"/conversations/{conversation_id}/messages").status_code == 404
        assert owner.get("/conversations").json()["conversations"] == []
        assert other.get("/conversations").json()["conversations"] == []


def test_sidebar_orders_most_recent_first(monkeypatch) -> None:
    repo = FakeConversationRepository()
    store = ConversationStore(repo=repo)
    monkeypatch.setattr(conversations_routes, "get_conversation_store", lambda: store)
    monkeypatch.setattr(agent_service, "get_conversation_store", lambda: store)
    fake_auth = FakeAuthService()
    monkeypatch.setattr(auth_routes, "login_rate_limiter", LoginRateLimiter())
    monkeypatch.setattr(
        auth_service, "authenticate_login", fake_auth.authenticate_login
    )
    monkeypatch.setattr(auth_service, "get_active_user", fake_auth.get_active_user)
    monkeypatch.setattr(auth_service, "revoke_session", fake_auth.revoke_session)
    graph = _Graph()
    _run(store, graph, "older chat")  # conversation c1
    asyncio.run(
        agent_service.run_agent(
            "newer chat",
            _ctx("E102", "c2"),
            store=store,
            graph=graph,
        )
    )
    # Touch c1 again so it becomes the newest.
    _run(store, graph, "follow up")

    with TestClient(app) as client:
        assert _login(client).status_code == 200
        rows = client.get("/conversations").json()["conversations"]
    assert [row["conversation_id"] for row in rows] == ["c1", "c2"]
