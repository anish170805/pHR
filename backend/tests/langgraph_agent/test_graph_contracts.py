"""End-to-end graph route and failure-contract tests without live services."""

from __future__ import annotations

import asyncio
import importlib
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.models.context import build_agent_context, build_initial_state  # noqa: E402
from langgraph_agent.nodes.mcp_node import mcp_execution  # noqa: E402
from langgraph_agent.nodes.output_validation_node import validate_output  # noqa: E402
from langgraph_agent.nodes.rag_node import rag_retrieval  # noqa: E402
from langgraph_agent.nodes.response_node import generate_response  # noqa: E402


class _AnswerModel:
    def __init__(self, answer: str = "Grounded answer.", used_sources=None) -> None:
        self.answer = answer
        self.used_sources = used_sources or []
        self.calls = 0

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, _messages):
        self.calls += 1
        return {"answer": self.answer, "used_sources": self.used_sources}


class _SelectionModel:
    def __init__(self, selection: dict) -> None:
        self.selection = selection

    def invoke(self, _messages):
        return self.selection


def _state(message: str, **updates) -> dict:
    context = build_agent_context(
        employee_id="E101",
        role="employee",
        conversation_id="contract-test",
        channel="text",
    )
    state = build_initial_state(context, message)
    state.update(updates)
    return state


def _policy_chunk() -> dict:
    return {
        "chunk_id": "chunk-1",
        "document_id": "HR-LEAVE-001",
        "document_title": "Leave Policy",
        "department": "HR",
        "category": "Leave",
        "section": "Carry-forward",
        "section_path": "Leave Policy > Carry-forward",
        "source_file": "hr/leave_policy.md",
        "version": "1.0",
        "effective_date": "2026-01-01",
        "last_reviewed": "2026-01-01",
        "status": "active",
        "chunk_index": 0,
        "content_hash": "hash-1",
        "allowed_roles": ["Employee"],
        "text": "Earned leave can carry forward up to 30 days.",
    }


def test_missing_rag_evidence_is_not_retried_and_mcp_answer_is_partial() -> None:
    state = _state("Is my leave balance enough under policy?")
    retrieval_calls = 0

    def no_evidence(_query, **_kwargs):
        nonlocal retrieval_calls
        retrieval_calls += 1
        return []

    rag_update = rag_retrieval(state, retrieve=no_evidence)
    assert retrieval_calls == 1
    assert rag_update == {"retrieved_chunks": [], "rag_error": None}

    model = _AnswerModel("Your record shows 6 casual leave days.")
    result = generate_response(
        {
            **state,
            "routes": ["RAG", "MCP"],
            **rag_update,
            "mcp_result": {"balances": [{"leave_type": "casual", "remaining": 6}]},
        },
        llms=(lambda: model,),
    )
    assert result["partial"] is True
    assert result["failed_sources"] == ["RAG"]
    assert "couldn't find relevant policy evidence" in result["response"]
    assert model.calls == 1


def test_mcp_authorization_failures_are_recorded_without_leaking_data() -> None:
    selection = {
        "tool": "get_employee_leave_balance",
        "target_employee_id": "E103",
        "leave_type": "casual",
    }
    employee_state = _state("Show E103's casual leave balance")
    employee_calls = []

    async def unexpected_employee_call(*_args, **_kwargs):
        employee_calls.append("called")
        return {"ok": True, "data": {"remaining": 99}}

    employee_result = asyncio.run(
        mcp_execution(
            employee_state,
            llm=_SelectionModel(selection),
            call=unexpected_employee_call,
        )
    )
    assert employee_result["mcp_error"] == "FORBIDDEN"
    assert employee_calls == []

    hr_state = _state("Show E103's casual leave balance", role="HR")

    async def server_denies(_employee_id, tool, _args, *, timeout_seconds=None):
        return {
            "tool": tool,
            "ok": False,
            "data": None,
            "error_code": "FORBIDDEN",
        }

    server_result = asyncio.run(
        mcp_execution(hr_state, llm=_SelectionModel(selection), call=server_denies)
    )
    assert server_result["mcp_error"] == "FORBIDDEN"
    assert server_result["mcp_result"] is None


def test_invalid_citation_is_blocked_and_removed() -> None:
    state = _state(
        "What does the policy say?",
        routes=["RAG"],
        retrieved_chunks=[_policy_chunk()],
        response="The policy permits carry-forward.",
        citations=[
            {
                "document_id": "UNRETRIEVED",
                "document_title": "Invented Source",
                "section_path": "Unknown",
                "version": "9.9",
            }
        ],
    )

    result = validate_output(state)
    assert result["execution_status"] == "BLOCKED"
    assert result["validation_errors"] == [
        "UNKNOWN_CITATION",
        "INVALID_CITATION_REFERENCES",
    ]
    assert result["citations"] == []
    assert result["partial"] is False


def test_malformed_answer_output_is_bounded_and_never_reaches_user() -> None:
    class _MalformedModel(_AnswerModel):
        def invoke(self, _messages):
            self.calls += 1
            return {"answer": "missing source references"}

    model = _MalformedModel()
    state = _state(
        "Show my profile",
        routes=["MCP"],
        mcp_result={"job_title": "Analyst"},
    )
    generated = generate_response(state, llms=(lambda: model,))
    state.update(generated)

    validated = validate_output(state)
    assert model.calls == 3
    assert generated["response_error"] == "GENERATION_FAILED"
    assert generated["response"] != "missing source references"
    assert validated["execution_status"] == "FAILED"


@pytest.mark.parametrize(
    ("query", "routes", "expected_calls", "expected_status"),
    [
        ("rag", ["RAG"], ["RAG"], "SUCCESS"),
        ("mcp", ["MCP"], ["MCP"], "SUCCESS"),
        ("both", ["RAG", "MCP"], ["RAG", "MCP"], "SUCCESS"),
        ("reject", ["REJECT"], [], "SUCCESS"),
        ("clarify", ["CLARIFY"], [], "SUCCESS"),
        ("router-failure", [], [], "FAILED"),
    ],
)
def test_all_routing_combinations_end_to_end(
    query: str,
    routes: list[str],
    expected_calls: list[str],
    expected_status: str,
) -> None:
    graph_module = importlib.import_module("langgraph_agent.graph")
    parallel_module = importlib.import_module("langgraph_agent.nodes.parallel_node")
    calls: list[str] = []
    barrier = threading.Barrier(2)

    def fake_router(state, **_kwargs):
        return {"routes": routes, "routing_reason": "test route"}

    def fake_rag(state, **_kwargs):
        calls.append("RAG")
        if query == "both":
            barrier.wait(timeout=3)
        return {"retrieved_chunks": [_policy_chunk()], "rag_error": None}

    async def fake_mcp(_state, **_kwargs):
        calls.append("MCP")
        if query == "both":
            await asyncio.to_thread(barrier.wait, 3)
        return {
            "tool_call": {"tool": "get_my_profile", "args": {}},
            "mcp_result": {"job_title": "Analyst"},
            "mcp_error": None,
        }

    def fake_response(_state, **_kwargs):
        return {
            "response": "End-to-end route check passed.",
            "citations": [],
            "partial": False,
            "failed_sources": [],
            "response_error": None,
        }

    with (
        patch.object(graph_module, "intent_router", fake_router),
        patch.object(graph_module, "rag_retrieval", fake_rag),
        patch.object(graph_module, "mcp_execution", fake_mcp),
        patch.object(graph_module, "generate_response", fake_response),
        patch.object(parallel_module, "rag_retrieval", fake_rag),
        patch.object(parallel_module, "mcp_execution", fake_mcp),
    ):
        app = graph_module.build_graph()
        result = asyncio.run(app.ainvoke(_state(query)))

    assert sorted(calls) == sorted(expected_calls)
    assert result["routes"] == routes
    assert result["execution_status"] == expected_status


def test_invalid_router_combination_fails_closed_without_branch_execution() -> None:
    graph_module = importlib.import_module("langgraph_agent.graph")
    routing_module = importlib.import_module("langgraph_agent.node_logics.routing")
    calls = []

    class _InvalidRouter:
        def __init__(self) -> None:
            self.calls = 0

        def with_structured_output(self, *_args, **_kwargs):
            return self

        def invoke(self, _messages):
            self.calls += 1
            return {"routes": ["RAG", "REJECT"], "reason": "invalid combination"}

    router = _InvalidRouter()

    def unexpected_branch(_state):
        calls.append("branch")
        return {"retrieved_chunks": [], "rag_error": "RETRIEVAL_FAILED"}

    with (
        patch.object(routing_module, "get_router_llm", return_value=router),
        patch.object(
            routing_module,
            "get_router_fallback_llm",
            side_effect=TypeError("fallback should not be called"),
        ),
        patch.object(graph_module, "rag_retrieval", unexpected_branch),
    ):
        app = graph_module.build_graph()
        result = asyncio.run(app.ainvoke(_state("invalid route")))

    assert result["routes"] == []
    assert router.calls == 2
    assert calls == []
    assert result["execution_status"] == "FAILED"
