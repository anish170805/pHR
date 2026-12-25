"""Unit tests for token-based chunking."""

from __future__ import annotations

import sys
from pathlib import Path

import tiktoken

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from rag.chunking import chunk_documents  # noqa: E402


def _encoding_tokens(text: str) -> int:
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def _loaded_document(content: str) -> dict:
    return {
        "content": content,
        "metadata": {
            "source": "hr/test_policy.md",
            "document_id": "HR-900",
            "title": "Test Policy",
            "department": "HR",
            "category": "Leave",
            "version": "1.0",
            "status": "active",
            "allowed_roles": ["Employee", "HR"],
        },
    }


def test_chunks_respect_token_limit() -> None:
    content = (
        "# Test Policy\n\n## Section\n\n"
        + "This is a sentence about leave policy and employee eligibility. " * 120
    )
    result = chunk_documents(
        [_loaded_document(content)],
        base_dir=Path("."),
        chunk_size=100,
        chunk_overlap=10,
    )
    chunks = result["chunks"]
    assert len(chunks) > 1
    for chunk in chunks:
        assert _encoding_tokens(chunk["text"]) <= 100


def test_chunk_size_env_vars_are_used(monkeypatch) -> None:
    content = "# Test Policy\n\n" + "leave policy rules apply to employees. " * 80
    monkeypatch.setenv("CHUNK_SIZE_TOKENS", "40")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "5")
    result = chunk_documents(
        [_loaded_document(content)],
        base_dir=Path("."),
    )
    assert len(result["chunks"]) > 1
    for chunk in result["chunks"]:
        assert _encoding_tokens(chunk["text"]) <= 40


def test_invalid_chunk_settings_raise() -> None:
    try:
        chunk_documents(
            [_loaded_document("# Test\n\ncontent")],
            base_dir=Path("."),
            chunk_size=10,
            chunk_overlap=10,
        )
    except ValueError:
        return
    raise AssertionError("Expected ValueError for overlap >= chunk_size")
