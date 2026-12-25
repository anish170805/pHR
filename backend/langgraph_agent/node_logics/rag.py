"""RAG retrieval node helpers and evidence-sufficiency handling."""

from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

from langchain_core.documents import Document as LangChainDocument

from ..models.schema import Citation, RetrievalResult, RetrievedChunk
from ..models.states import AgentState
from rag.retrieval import RetrievalAuthorizationError, RetrievalError, retrieve_documents

logger = logging.getLogger(__name__)


def _chunk_from_document(document: LangChainDocument) -> RetrievedChunk:
    metadata = dict(document.metadata or {})
    score: float | None = None
    for key in ("cosine_similarity", "rrf_score"):
        value = metadata.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            score = float(value)
            break
    allowed_roles = metadata.get("allowed_roles")
    return RetrievedChunk(
        chunk_id=str(metadata.get("chunk_id", "")),
        document_id=str(metadata.get("document_id", "")),
        document_title=str(metadata.get("document_title", "")),
        department=str(metadata.get("department", "")),
        category=str(metadata.get("category", "")),
        section=str(metadata.get("section", "")),
        section_path=str(metadata.get("section_path", "")),
        source_file=str(metadata.get("source_file", "")),
        version=str(metadata.get("version", "")),
        effective_date=str(metadata.get("effective_date", "")),
        last_reviewed=str(metadata.get("last_reviewed", "")),
        status=str(metadata.get("status", "")),
        chunk_index=int(metadata.get("chunk_index", 0)),
        content_hash=str(metadata.get("content_hash", "")),
        allowed_roles=list(allowed_roles) if isinstance(allowed_roles, (list, tuple)) else [],
        text=document.page_content,
        score=score,
    )


def build_retrieval_result(
    documents: Sequence[LangChainDocument | RetrievedChunk | dict[str, Any]],
    *,
    sufficient: bool | None = None,
) -> RetrievalResult:
    """Build a ``RetrievalResult`` and mark evidence insufficient when empty."""
    chunks: list[RetrievedChunk] = []
    for item in documents:
        if isinstance(item, LangChainDocument):
            chunks.append(_chunk_from_document(item))
        elif isinstance(item, RetrievedChunk):
            chunks.append(item)
        elif isinstance(item, dict):
            metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else item
            page_content = item.get("page_content", item.get("text", ""))
            document = LangChainDocument(
                page_content=str(page_content),
                metadata=dict(metadata),
            )
            chunks.append(_chunk_from_document(document))
        else:
            raise TypeError(f"Unsupported retrieval item type: {type(item).__name__}")

    is_sufficient = bool(chunks) if sufficient is None else bool(sufficient) and bool(chunks)
    if not is_sufficient:
        return RetrievalResult(chunks=[], sufficient=False, citations=[])

    citations: list[Citation] = []
    seen: set[tuple[str, str, str, str]] = set()
    for chunk in chunks:
        key = (
            chunk.document_title,
            chunk.document_id,
            chunk.section_path,
            chunk.version,
        )
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                document_title=chunk.document_title,
                document_id=chunk.document_id,
                section_path=chunk.section_path,
                version=chunk.version,
            )
        )
    return RetrievalResult(chunks=chunks, sufficient=True, citations=citations)


def rag_retrieval_node(
    state: AgentState,
    *,
    retrieve: Callable[..., list[LangChainDocument]] | None = None,
    embeddings: Any = None,
    collection_name: str | None = None,
    min_similarity: float | None = None,
) -> dict[str, Any]:
    """Retrieve authorized policy evidence, or mark evidence insufficient.

    Below-threshold chunks are excluded by the retriever; if none remain, the
    node returns an empty ``retrieved_chunks`` list with no ``rag_error`` (no
    evidence is not a technical failure and is not retried).
    """
    retriever = retrieve or retrieve_documents
    kwargs: dict[str, Any] = {
        "role": state["role"],
        "embeddings": embeddings,
        "collection_name": collection_name,
        "min_similarity": min_similarity,
    }
    try:
        documents = retriever(state["user_message"], **kwargs)
    except RetrievalAuthorizationError:
        logger.warning("RAG retrieval denied for role %r.", state.get("role"))
        return {"retrieved_chunks": [], "rag_error": "FORBIDDEN"}
    except RetrievalError as exc:
        logger.warning("RAG retrieval failed: %s", type(exc).__name__)
        return {"retrieved_chunks": [], "rag_error": "RETRIEVAL_FAILED"}
    except Exception as exc:  # noqa: BLE001 - normalize unexpected retrieval failures
        logger.warning("RAG retrieval failed unexpectedly: %s", type(exc).__name__)
        return {"retrieved_chunks": [], "rag_error": "RETRIEVAL_FAILED"}

    if not documents:
        return {"retrieved_chunks": [], "rag_error": None}

    result = build_retrieval_result(documents)
    return {
        "retrieved_chunks": [
            chunk.model_dump() for chunk in result.chunks
        ],
        "rag_error": None,
    }


__all__ = [
    "build_retrieval_result",
    "rag_retrieval_node",
]
