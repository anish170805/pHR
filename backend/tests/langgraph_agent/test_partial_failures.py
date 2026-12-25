"""Partial-answer and branch-failure behavior for the LangGraph response path."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.nodes.output_validation_node import validate_output  # noqa: E402
from langgraph_agent.nodes.response_node import generate_response  # noqa: E402


class _AnswerModel:
    def __init__(self, answer: str = "Verified from the available source.") -> None:
        self.answer = answer

    def with_structured_output(self, *_args, **_kwargs):
        return self

    def invoke(self, _messages):
        return {"answer": self.answer, "used_sources": []}


def _state(**updates) -> dict:
    state = {
        "user_message": "Do I have enough leave under the policy?",
        "conversation_context": [],
        "routes": ["RAG", "MCP"],
        "retrieved_chunks": [],
        "rag_error": None,
        "mcp_result": None,
        "mcp_error": None,
        "response": "",
        "citations": [],
        "partial": False,
        "failed_sources": [],
        "response_error": None,
    }
    state.update(updates)
    return state


def test_rag_failure_returns_mcp_partial_and_discloses_missing_policy() -> None:
    result = generate_response(
        _state(
            rag_error="RETRIEVAL_FAILED",
            mcp_result={"balances": [{"leave_type": "casual", "remaining": 6}]},
        ),
        llms=(lambda: _AnswerModel("Your employee record shows 6 casual days."),),
    )

    assert result["partial"] is True
    assert result["failed_sources"] == ["RAG"]
    assert "Your employee record shows 6 casual days." in result["response"]
    assert "Policy search is unavailable" in result["response"]
    assert result["response_error"] is None


def test_mcp_failure_returns_policy_partial_and_discloses_missing_record() -> None:
    result = generate_response(
        _state(
            retrieved_chunks=[
                {
                    "document_title": "Leave Policy",
                    "section_path": "Carry-forward",
                    "text": "Earned leave can carry forward up to 30 days.",
                }
            ],
            mcp_error="UPSTREAM_ERROR",
        ),
        llms=(lambda: _AnswerModel("The policy allows carry-forward."),),
    )

    assert result["partial"] is True
    assert result["failed_sources"] == ["MCP"]
    assert "The policy allows carry-forward." in result["response"]
    assert "couldn't fetch your record" in result["response"]


def test_no_relevant_policy_evidence_with_mcp_data_is_partial() -> None:
    result = generate_response(
        _state(mcp_result={"profile": {"job_title": "Analyst"}}),
        llms=(lambda: _AnswerModel("Your record lists the analyst role."),),
    )

    assert result["partial"] is True
    assert result["failed_sources"] == ["RAG"]
    assert "couldn't find relevant policy evidence" in result["response"]


def test_empty_mcp_record_with_policy_evidence_is_partial() -> None:
    result = generate_response(
        _state(
            retrieved_chunks=[
                {
                    "document_title": "Leave Policy",
                    "section_path": "Carry-forward",
                    "text": "Earned leave can carry forward up to 30 days.",
                }
            ],
            mcp_result={},
        ),
        llms=(lambda: _AnswerModel("The policy allows carry-forward."),),
    )

    assert result["partial"] is True
    assert result["failed_sources"] == ["MCP"]
    assert "couldn't find a usable employee record" in result["response"]


def test_both_unavailable_returns_controlled_response_without_calling_llm() -> None:
    def unexpected_llm():
        raise AssertionError("LLM should not run when both sources are unavailable")

    result = generate_response(
        _state(rag_error="RETRIEVAL_FAILED", mcp_error="UPSTREAM_ERROR"),
        llms=(unexpected_llm,),
    )

    assert result["partial"] is False
    assert result["failed_sources"] == ["RAG", "MCP"]
    assert "couldn't verify" in result["response"]
    assert result["response_error"] is None


@pytest.mark.parametrize(
    ("rag_chunks", "rag_error", "mcp_result", "mcp_error", "expected"),
    [
        ([{}], None, None, "UPSTREAM_ERROR", "PARTIAL"),
        ([], "RETRIEVAL_FAILED", {"profile": "ok"}, None, "PARTIAL"),
        ([], "RETRIEVAL_FAILED", None, "UPSTREAM_ERROR", "FAILED"),
        ([{}], None, {"profile": "ok"}, None, "SUCCESS"),
    ],
)
def test_output_status_uses_usable_branch_results(
    rag_chunks, rag_error, mcp_result, mcp_error, expected
) -> None:
    state = _state(
        retrieved_chunks=rag_chunks,
        rag_error=rag_error,
        mcp_result=mcp_result,
        mcp_error=mcp_error,
        response="A safe answer.",
    )

    assert validate_output(state)["execution_status"] == expected


def test_response_generation_failure_is_not_reported_as_partial_success() -> None:
    state = _state(
        retrieved_chunks=[{"document_title": "Policy", "section_path": "A", "text": "Evidence."}],
        mcp_error="UPSTREAM_ERROR",
        response_error="GENERATION_FAILED",
        response="Something went wrong on our side.",
    )

    assert validate_output(state)["execution_status"] == "FAILED"


def test_bad_primary_output_retries_same_provider_without_fallback() -> None:
    primary_calls = 0
    fallback_builds = 0

    class _BadOutputModel(_AnswerModel):
        def invoke(self, _messages):
            nonlocal primary_calls
            primary_calls += 1
            raise ValueError("invalid structured output")

    def fallback_builder():
        nonlocal fallback_builds
        fallback_builds += 1
        return _AnswerModel()

    result = generate_response(
        _state(mcp_result={"profile": {"job_title": "Analyst"}}),
        llms=(lambda: _BadOutputModel(), fallback_builder),
    )

    assert primary_calls == 2
    assert fallback_builds == 0
    assert result["response_error"] == "GENERATION_FAILED"
    assert result["partial"] is False

