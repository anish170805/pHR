"""Retry only transient retrieval failures; no live services."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest
from weaviate.exceptions import WeaviateQueryError

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.nodes.rag_node import rag_retrieval  # noqa: E402
from rag.retrieval import RetrievalConfigError, RetrievalQueryError  # noqa: E402


def _wrapped(cause: Exception) -> Exception:
    error = RetrievalQueryError("query failed")
    error.__cause__ = cause
    return error


def _grpc(details: str) -> Exception:
    return _wrapped(WeaviateQueryError(details, "GRPC search"))


@pytest.mark.parametrize(
    ("error", "calls", "code"),
    [
        (_wrapped(httpx.ConnectError("down")), 3, "RETRIEVAL_FAILED"),
        (_grpc("status = StatusCode.UNAVAILABLE"), 3, "RETRIEVAL_FAILED"),
        (_grpc("invalid search term, only stopwords provided"), 1, "RETRIEVAL_ERROR"),
        (RetrievalConfigError("collection does not exist"), 1, "RETRIEVAL_ERROR"),
        (ValueError("bad"), 1, "RETRIEVAL_ERROR"),
        (None, 1, None),  # no relevant documents
    ],
)
def test_retry_policy(error, calls, code) -> None:
    made = []

    def retrieve(_query, **_kwargs):
        made.append(1)
        if error:
            raise error
        return []

    state = {"user_message": "q", "conversation_context": [], "role": "Employee"}
    update = rag_retrieval(state, retrieve=retrieve)
    assert (len(made), update["rag_error"]) == (calls, code)
