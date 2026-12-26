"""In-memory session context tests; no live services."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.models.context import build_agent_context  # noqa: E402
from app.security.agent_errors import AgentUnavailableError  # noqa: E402
from app.security.rate_limit import SlidingWindowRateLimiter  # noqa: E402
from services.agent_service import run_agent  # noqa: E402
from services.session_store import SessionAccessError, SessionStore  # noqa: E402


class _Graph:
    def __init__(self, routes=("RAG",), error=None) -> None:
        self.routes = list(routes)
        self.error = error
        self.seen: list[list[dict]] = []

    async def ainvoke(self, state):
        self.seen.append(state["conversation_context"])
        await asyncio.sleep(0.01)
        return {
            **state,
            "routes": self.routes,
            "response": f"re: {state['user_message']}",
            "response_error": self.error,
        }


class _AllowGuard:
    async def is_injection(self, message: str) -> bool:
        return False


def _ctx(employee_id="E101", conversation_id="c1", role="employee"):
    return build_agent_context(
        employee_id=employee_id,
        role=role,
        conversation_id=conversation_id,
        channel="text",
    )


def _store(**kwargs) -> SessionStore:
    defaults = dict(
        max_messages=4, max_message_chars=100, ttl_seconds=60, max_sessions=10
    )
    return SessionStore(**{**defaults, **kwargs})


def _run(store, graph, message="hi", ctx=None):
    return asyncio.run(
        run_agent(
            message,
            ctx or _ctx(),
            store=store,
            graph=graph,
            injection_guard=_AllowGuard(),
            rate_limiter=SlidingWindowRateLimiter(limit=1000),
        )
    )


def _run_kwargs():
    return {
        "injection_guard": _AllowGuard(),
        "rate_limiter": SlidingWindowRateLimiter(limit=1000),
    }


def test_follow_up_sees_bounded_history() -> None:
    store, graph = _store(), _Graph()
    for message in ("one", "two", "three", "four"):
        _run(store, graph, message)
    assert graph.seen[0] == []
    assert [m["content"] for m in graph.seen[3]] == [
        "two",
        "re: two",
        "three",
        "re: three",
    ]


@pytest.mark.parametrize(
    "graph",
    [_Graph(routes=[]), _Graph(routes=["REJECT"]), _Graph(error="GENERATION_FAILED")],
)
def test_failed_and_rejected_turns_are_not_remembered(graph) -> None:
    store = _store()
    for _ in range(2):
        if graph.error == "GENERATION_FAILED":
            with pytest.raises(AgentUnavailableError):
                _run(store, graph)
        else:
            _run(store, graph)
    assert graph.seen[1] == []


def test_other_employee_cannot_use_or_clear_conversation() -> None:
    store, graph = _store(), _Graph()
    _run(store, graph)
    with pytest.raises(SessionAccessError):
        _run(store, graph, ctx=_ctx("E102"))
    with pytest.raises(SessionAccessError):
        store.clear("c1", "E102")
    assert len(graph.seen) == 1


def test_clear_role_change_and_expiry_reset_history() -> None:
    now = [0.0]
    store, graph = _store(clock=lambda: now[0]), _Graph()
    _run(store, graph)
    store.clear("c1", "E101")
    _run(store, graph)
    _run(store, graph, ctx=_ctx(role="hr"))
    now[0] = 61.0
    _run(store, graph, ctx=_ctx(role="hr"))
    assert graph.seen[1:] == [[], [], []]


def test_session_cap_drops_oldest() -> None:
    store, graph = _store(max_sessions=2), _Graph()
    for conversation_id in ("a", "b", "c", "a"):
        _run(store, graph, ctx=_ctx(conversation_id=conversation_id))
    assert graph.seen[3] == []


def test_concurrent_turns_on_one_conversation_run_in_order() -> None:
    store, graph = _store(), _Graph()

    async def both():
        await asyncio.gather(
            run_agent("one", _ctx(), store=store, graph=graph, **_run_kwargs()),
            run_agent("two", _ctx(), store=store, graph=graph, **_run_kwargs()),
        )

    asyncio.run(both())
    assert [m["content"] for m in graph.seen[1]] == ["one", "re: one"]


def test_clear_employee_ends_only_their_sessions_even_mid_turn() -> None:
    store, graph = _store(), _Graph()
    _run(store, graph, ctx=_ctx("E102", "other"))

    async def logout_mid_turn():
        turn = asyncio.create_task(
            run_agent("one", _ctx(), store=store, graph=graph, **_run_kwargs())
        )
        await asyncio.sleep(0)
        store.clear_employee("E101")
        await turn

    asyncio.run(logout_mid_turn())
    _run(store, graph)
    _run(store, graph, ctx=_ctx("E102", "other"))
    assert graph.seen[2] == []
    assert len(graph.seen[3]) == 2


def test_lifecycle_sweeps_idle_sessions_and_wipes_on_exit() -> None:
    now = [0.0]
    store, graph = _store(clock=lambda: now[0]), _Graph()

    async def scenario():
        async with store.lifecycle(interval=0.01):
            await run_agent("one", _ctx(), store=store, graph=graph, **_run_kwargs())
            now[0] = 61.0
            await asyncio.sleep(0.05)
            assert store.cleanup() == 0 and not store._sessions
            await run_agent("two", _ctx(), store=store, graph=graph, **_run_kwargs())
        assert not store._sessions

    asyncio.run(scenario())
