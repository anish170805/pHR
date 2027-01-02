"""Unit tests for dense cosine thresholding and RAG insufficient logic."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import rag.retrieval as retrieval  # noqa: E402
from langgraph_agent.node_logics.rag import (  # noqa: E402
    build_retrieval_result,
    rag_retrieval_node,
)


def _fake_object(chunk_id: str, text: str, vector: list[float], score: float) -> SimpleNamespace:
    return SimpleNamespace(
        uuid=chunk_id,
        vector={"default": vector},
        metadata=SimpleNamespace(score=score, distance=None),
        properties={
            "chunk_id": chunk_id,
            "document_id": "HR-001",
            "document_title": "Leave Policy",
            "department": "HR",
            "category": "Leave",
            "section": "General",
            "section_path": "Leave Policy > General",
            "source_file": "hr/leave_policy.md",
            "version": "1.0",
            "effective_date": "2026-01-01",
            "last_reviewed": "2026-01-01",
            "status": "active",
            "chunk_index": 0,
            "content_hash": "abc",
            "allowed_roles": ["Employee", "HR"],
            "text": text,
        },
    )


class _FakeCollection:
    def __init__(self, objects):
        self._objects = objects
        self.query = SimpleNamespace(hybrid=self._hybrid)
        self.last_kwargs = None

    def _hybrid(self, **kwargs):
        self.last_kwargs = kwargs
        return SimpleNamespace(objects=self._objects)


class _FakeClient:
    def __init__(self, collection):
        self._collection = collection
        self.collections = SimpleNamespace(get=lambda _name: self._collection)

    def close(self):
        pass


def _run_retrieve(objects, min_similarity, *, alpha=None):
    collection = _FakeCollection(objects)
    client = _FakeClient(collection)
    with (
        patch.object(retrieval, "initialize_embeddings", return_value=object()),
        patch.object(retrieval, "connect_weaviate", return_value=client),
        patch.object(retrieval, "_validate_collection_exists"),
        patch.object(retrieval, "embed_query", return_value=[1.0, 0.0]),
        patch.object(retrieval, "_close_client"),
    ):
        docs = retrieval.retrieve_documents(
            "leave policy",
            k=3,
            role="Employee",
            min_similarity=min_similarity,
            alpha=alpha,
        )
    return docs, collection


def test_query_gate_returns_all_results_when_best_cosine_passes() -> None:
    relevant = _fake_object("c1", "relevant leave policy", [1.0, 0.0], 0.9)
    low = _fake_object("c2", "lower similarity text", [0.1, 0.995], 0.1)
    docs, collection = _run_retrieve([relevant, low], 0.5)
    assert [doc.metadata["chunk_id"] for doc in docs] == ["c1", "c2"]
    assert docs[0].metadata["cosine_similarity"] == 1.0
    assert collection.last_kwargs["include_vector"] is True


def test_query_gate_returns_empty_when_best_cosine_fails() -> None:
    low = _fake_object("c1", "low similarity", [0.1, 0.995], 0.1)
    docs, _ = _run_retrieve([low], 0.5)
    assert docs == []


def test_gate_uses_all_candidates_but_returns_only_k() -> None:
    low = [
        _fake_object(f"c{i}", "low similarity", [0.1, 0.995], 0.5) for i in range(1, 4)
    ]
    strong = _fake_object("c4", "strong match", [1.0, 0.0], 0.1)
    docs, collection = _run_retrieve([*low, strong], 0.5)
    assert [doc.metadata["chunk_id"] for doc in docs] == ["c1", "c2", "c3"]
    assert collection.last_kwargs["limit"] == retrieval.GATE_CANDIDATES


def test_hybrid_alpha_is_configurable() -> None:
    relevant = _fake_object("c1", "relevant leave policy", [1.0, 0.0], 0.9)
    _, collection = _run_retrieve([relevant], 0.5, alpha=0.7)
    assert collection.last_kwargs["alpha"] == 0.7


def test_hybrid_alpha_defaults_and_env_override() -> None:
    relevant = _fake_object("c1", "relevant leave policy", [1.0, 0.0], 0.9)
    assert retrieval.DEFAULT_HYBRID_ALPHA == 0.7
    with patch.dict("os.environ", {"RETRIEVAL_HYBRID_ALPHA": "0.8"}):
        _, env_collection = _run_retrieve([relevant], 0.5)
    assert env_collection.last_kwargs["alpha"] == 0.8


def test_min_similarity_default_and_env_override() -> None:
    assert retrieval.DEFAULT_MIN_SIMILARITY == 0.35
    with patch.dict("os.environ", {"RETRIEVAL_MIN_SIMILARITY": "0.45"}):
        assert retrieval._resolve_min_similarity(None) == 0.45


def test_rag_node_marks_insufficient_with_no_error() -> None:
    state = {
        "user_message": "what is the policy?",
        "role": "Employee",
    }
    calls = []

    def fake_retrieve(query, **kwargs):
        calls.append((query, kwargs))
        return []

    update = rag_retrieval_node(state, retrieve=fake_retrieve)
    assert update == {"retrieved_chunks": [], "rag_error": None}
    assert calls[0][1]["role"] == "Employee"


def test_build_retrieval_result_sufficient_flags() -> None:
    doc = Document(
        page_content="Leave entitlement is 20 days.",
        metadata={
            "chunk_id": "c1",
            "document_id": "HR-001",
            "document_title": "Leave Policy",
            "department": "HR",
            "category": "Leave",
            "section": "General",
            "section_path": "Leave Policy > General",
            "source_file": "hr/leave_policy.md",
            "version": "1.0",
            "effective_date": "2026-01-01",
            "last_reviewed": "2026-01-01",
            "status": "active",
            "chunk_index": 0,
            "content_hash": "abc",
            "allowed_roles": ["Employee"],
            "cosine_similarity": 0.8,
        },
    )
    result = build_retrieval_result([doc])
    assert result.sufficient is True
    assert len(result.chunks) == 1
    assert result.chunks[0].score == 0.8
    assert len(result.citations) == 1

    empty = build_retrieval_result([])
    assert empty.sufficient is False
    assert empty.chunks == []
    assert empty.citations == []
