"""RAG runtime reuse/warmup and off-event-loop retrieval tests."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import rag.retrieval as retrieval  # noqa: E402
from langgraph_agent.models.context import build_agent_context, build_initial_state  # noqa: E402
from langgraph_agent.nodes import rag_node  # noqa: E402
from rag.retrieval import RetrievalQueryError  # noqa: E402


class _Collection:
    def __init__(self) -> None:
        self.query = SimpleNamespace(hybrid=self._hybrid)

    def _hybrid(self, **_kwargs):
        return SimpleNamespace(objects=[])


class _Client:
    def __init__(self) -> None:
        self.collection = _Collection()
        self.closed = 0
        self.collections = SimpleNamespace(get=lambda _name: self.collection)

    def close(self) -> None:
        self.closed += 1


def test_retrieval_reuses_embedder_client_and_validation() -> None:
    calls = {"embed_init": 0, "connect": 0, "validate": 0}
    client = _Client()

    def fake_embed_init():
        calls["embed_init"] += 1
        return object()

    def fake_connect():
        calls["connect"] += 1
        return client

    def fake_validate(_client, _name):
        calls["validate"] += 1

    try:
        with (
            patch.object(retrieval, "initialize_embeddings", new=fake_embed_init),
            patch.object(retrieval, "connect_weaviate", new=fake_connect),
            patch.object(
                retrieval, "_validate_collection_exists", new=fake_validate
            ),
            patch.object(retrieval, "embed_query", return_value=[1.0, 0.0]),
        ):
            for _ in range(2):
                assert (
                    retrieval.retrieve_documents("leave policy", role="Employee") == []
                )
            retrieval.warmup_retrieval()

        assert calls == {"embed_init": 1, "connect": 1, "validate": 1}
        assert client.closed == 0
        retrieval.close_retrieval_resources()
        assert client.closed == 1
    finally:
        retrieval.close_retrieval_resources()


def test_async_rag_node_runs_retrieval_off_event_loop_and_async_backoff(
    monkeypatch,
) -> None:
    main_thread = threading.current_thread().ident
    seen_threads: list[int | None] = []

    def retrieve(query, **_kwargs):
        seen_threads.append(threading.current_thread().ident)
        if len(seen_threads) < 3:
            error = RetrievalQueryError("temporary")
            error.__cause__ = ConnectionError("down")
            raise error
        return []

    monkeypatch.setattr(rag_node, "BACKOFF_SECONDS", 0)
    monkeypatch.setattr(
        rag_node.time,
        "sleep",
        lambda _seconds: (_ for _ in ()).throw(AssertionError("blocking sleep used")),
    )

    ctx = build_agent_context(
        employee_id="E102",
        role="employee",
        conversation_id="timing",
        channel="text",
    )
    state = build_initial_state(ctx, "what is the leave policy?")

    started = time.perf_counter()
    update = asyncio.run(rag_node.rag_retrieval_async(state, retrieve=retrieve))
    elapsed = time.perf_counter() - started

    assert update == {"retrieved_chunks": [], "rag_error": None}
    assert len(seen_threads) == 3
    assert all(thread_id != main_thread for thread_id in seen_threads)
    assert elapsed < 0.5


@pytest.mark.parametrize(
    "error",
    [
        RetrievalQueryError("permanent"),
        ValueError("bad query"),
    ],
)
def test_async_rag_node_does_not_retry_permanent_errors(error) -> None:
    calls = 0

    def retrieve(_query, **_kwargs):
        nonlocal calls
        calls += 1
        raise error

    ctx = build_agent_context(
        employee_id="E102",
        role="employee",
        conversation_id="timing",
        channel="text",
    )
    state = build_initial_state(ctx, "what is the leave policy?")
    update = asyncio.run(rag_node.rag_retrieval_async(state, retrieve=retrieve))
    assert calls == 1
    assert update["rag_error"] == "RETRIEVAL_ERROR"
