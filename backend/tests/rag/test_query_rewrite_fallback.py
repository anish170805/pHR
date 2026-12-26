"""RAG follow-up rewrite fallback behavior without live services."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.nodes import rag_node  # noqa: E402


class _DownPrimary:
    def invoke(self, _messages):
        raise RuntimeError("primary provider down")


class _WorkingFallback:
    def __init__(self, query: str) -> None:
        self.query = query

    def invoke(self, _messages):
        class _Response:
            content = self.query

        return _Response()


def test_query_rewrite_falls_back_when_primary_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(rag_node, "get_query_rewrite_llm", lambda: _DownPrimary())
    monkeypatch.setattr(
        rag_node,
        "get_query_rewrite_fallback_llm",
        lambda: _WorkingFallback("standalone fallback query"),
    )
    seen: list[str] = []

    def retrieve(query, **_kwargs):
        seen.append(query)
        return []

    state = {
        "user_message": "What about mine?",
        "conversation_context": [
            {"role": "user", "content": "How many casual leaves are employees allowed?"}
        ],
        "role": "Employee",
    }

    update = rag_node.rag_retrieval(state, retrieve=retrieve)

    assert seen == ["standalone fallback query"]
    assert update == {"retrieved_chunks": [], "rag_error": None}
