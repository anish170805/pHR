"""Hybrid retrieval stage for the pHR RAG pipeline.

Reuses the existing Cohere embedding configuration and Weaviate Cloud
connection from ``embedding.py`` to retrieve the top-k most similar policy
chunks from the configured ``phr_policies`` collection.

Hybrid search combines BM25 keyword matching with dense vector similarity,
ranked by Rank-Fusion (RRF).  Access control is enforced in the Weaviate
query itself: only ``active`` chunks whose ``allowed_roles`` contain the
caller's role are returned. The caller's role must be resolved from trusted
authentication state (e.g. the verified JWT) and passed explicitly; it is
never derived from the query text.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import weaviate
from langchain_core.documents import Document as LangChainDocument
from langchain_core.embeddings import Embeddings
from weaviate.classes.query import Filter, HybridFusion, MetadataQuery

try:  # Support both package imports and direct script execution.
    from .bm25 import BM25_PROPERTIES
    from .embedding import (
        _PROPERTY_NAMES,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_TEXT_KEY,
        connect_weaviate,
        embed_query,
        initialize_embeddings,
    )
except ImportError:  # pragma: no cover - exercised when running as a script
    from bm25 import BM25_PROPERTIES  # type: ignore[no-redef]
    from embedding import (  # type: ignore[no-redef]
        _PROPERTY_NAMES,
        DEFAULT_COLLECTION_NAME,
        DEFAULT_TEXT_KEY,
        connect_weaviate,
        embed_query,
        initialize_embeddings,
    )

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 3

_METADATA_PROPERTIES = tuple(
    name for name in _PROPERTY_NAMES if name != DEFAULT_TEXT_KEY
)
_RETURN_PROPERTIES = [DEFAULT_TEXT_KEY, *_METADATA_PROPERTIES]

# Only active policy documents are retrievable (schema.md).
_ACTIVE_STATUS = "active"
_ALLOWED_ROLES = ("Employee", "HR", "IT", "Admin")


class RetrievalError(RuntimeError):
    """Base error for the retrieval stage."""


class RetrievalConfigError(RetrievalError):
    """Raised when retrieval configuration or the target collection is invalid."""


class RetrievalAuthorizationError(RetrievalError):
    """Raised when the caller role is missing or not a recognized role."""


class RetrievalQueryError(RetrievalError):
    """Raised when Weaviate or the embedding provider fails during retrieval."""


def _resolve_collection_name(collection_name: str | None = None) -> str:
    name = (
        collection_name
        or os.environ.get("WEAVIATE_COLLECTION")
        or DEFAULT_COLLECTION_NAME
    )
    name = str(name).strip()
    if not name:
        raise RetrievalConfigError("Weaviate collection name must not be empty.")
    return name


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("Query must be a non-empty string.")
    return query.strip()


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise RetrievalError("'k' must be a positive integer.")
    return k


def _validate_role(role: str) -> str:
    if not isinstance(role, str) or not role.strip():
        raise RetrievalAuthorizationError(
            "A caller role is required for policy retrieval."
        )
    normalized = role.strip()
    if normalized not in _ALLOWED_ROLES:
        raise RetrievalAuthorizationError(
            f"Unrecognized role {normalized!r}; expected one of "
            f"{', '.join(_ALLOWED_ROLES)}."
        )
    return normalized


def _build_access_filter(role: str) -> Filter:
    """Build the Weaviate pre-filter restricting results to authorized chunks."""
    return Filter.by_property("status").equal(_ACTIVE_STATUS) & (
        Filter.by_property("allowed_roles").contains_any([role])
    )


def _validate_retrieved_access(
    documents: list[LangChainDocument],
    role: str,
) -> None:
    """Defense-in-depth check that every returned chunk is authorized."""
    for document in documents:
        metadata = document.metadata or {}
        status = metadata.get("status")
        status_value = str(status).strip().lower() if status is not None else ""
        if status_value != _ACTIVE_STATUS:
            raise RetrievalQueryError(
                "Retrieved a document that is not active; refusing to return "
                "unfiltered results."
            )
        allowed_roles = metadata.get("allowed_roles")
        if not isinstance(allowed_roles, (list, tuple)) or role not in allowed_roles:
            raise RetrievalQueryError(
                "Retrieved a document not permitted for the caller role; "
                "refusing to return unauthorized results."
            )


def _close_client(client: weaviate.WeaviateClient) -> None:
    try:
        client.close()
    except Exception:  # noqa: BLE001 - cleanup must not mask the root error
        logger.debug("Failed to close Weaviate client cleanly.", exc_info=True)


def _validate_cosine_index(
    client: weaviate.WeaviateClient,
    collection_name: str,
) -> None:
    """Ensure the existing collection's vector index uses cosine distance."""
    try:
        config = client.collections.get(collection_name).config.get(simple=False)
    except Exception as exc:  # noqa: BLE001 - normalize config read errors
        raise RetrievalConfigError(
            f"Failed to read configuration for Weaviate collection "
            f"'{collection_name}' ({type(exc).__name__})."
        ) from exc

    vector_config = getattr(config, "vector_config", None) or {}
    default_vector = (
        vector_config.get("default") if isinstance(vector_config, dict) else None
    )
    if default_vector is not None:
        vector_index_config = getattr(default_vector, "vector_index_config", None)
    else:
        vector_index_config = getattr(config, "vector_index_config", None)

    distance = getattr(vector_index_config, "distance_metric", None)
    distance_value = getattr(distance, "value", distance)
    if str(distance_value).strip().lower() != "cosine":
        raise RetrievalConfigError(
            f"Weaviate collection '{collection_name}' uses vector distance "
            f"'{distance_value}', but cosine similarity is required."
        )


def _validate_collection_exists(
    client: weaviate.WeaviateClient,
    collection_name: str,
) -> None:
    """Ensure the collection exists and uses cosine distance."""
    if not client.collections.exists(collection_name):
        raise RetrievalConfigError(
            f"Weaviate collection '{collection_name}' does not exist. "
            "Run the ingestion pipeline first."
        )
    _validate_cosine_index(client, collection_name)


def _build_document(obj: Any, *, collection_name: str) -> LangChainDocument:
    """Convert a Weaviate object into a LangChain Document."""
    properties = dict(getattr(obj, "properties", None) or {})
    text = properties.pop(DEFAULT_TEXT_KEY, None)
    if not isinstance(text, str) or not text.strip():
        raise RetrievalQueryError(
            f"Object returned from Weaviate collection '{collection_name}' "
            f"has no valid '{DEFAULT_TEXT_KEY}' property."
        )

    metadata = {
        key: value for key, value in properties.items() if value is not None
    }
    score = getattr(getattr(obj, "metadata", None), "score", None)
    if score is not None:
        metadata["rrf_score"] = float(score)

    return LangChainDocument(page_content=text, metadata=metadata)


def retrieve_documents(
    query: str,
    k: int = DEFAULT_TOP_K,
    *,
    role: str,
    embeddings: Embeddings | None = None,
    collection_name: str | None = None,
) -> list[LangChainDocument]:
    """Retrieve the top-k authorized documents most similar to ``query``.

Hybrid search combines BM25 keyword matching with dense vector similarity,
ranked by Rank-Fusion (RRF).  Only ``active`` chunks whose ``allowed_roles``
contain the caller's role are eligible.

Args:
    query: Natural-language user query (used for BM25 keyword matching).
    k: Number of documents to return (default: 3).
    role: Caller role resolved from trusted auth state. Only active chunks
        whose ``allowed_roles`` include this role are eligible.
    embeddings: Optional pre-initialized embedding model from
        ``embedding.initialize_embeddings``. When omitted, the existing
        embedding configuration is initialized.
    collection_name: Optional collection override. Defaults to
        ``WEAVIATE_COLLECTION`` or ``phr_policies``.

Returns:
    LangChain ``Document`` objects ordered by hybrid similarity (closest
    first), preserving the policy metadata stored in Weaviate. Each
    document's metadata includes ``rrf_score`` (rank-fusion score).

Raises:
    RetrievalError: If the query or ``k`` is invalid.
    RetrievalAuthorizationError: If ``role`` is missing or unrecognized.
    RetrievalConfigError: If the collection is missing.
    RetrievalQueryError: If the embedding or Weaviate query fails, or if
        a retrieved chunk fails the authorization post-check.
"""
    normalized_query = _validate_query(query)
    resolved_k = _validate_k(k)
    resolved_role = _validate_role(role)
    resolved_name = _resolve_collection_name(collection_name)
    embedder = embeddings or initialize_embeddings()
    access_filter = _build_access_filter(resolved_role)

    client = connect_weaviate()
    try:
        _validate_collection_exists(client, resolved_name)

        try:
            query_vector = embed_query(normalized_query, embeddings=embedder)
        except Exception as exc:  # noqa: BLE001 - normalize embedding failures
            raise RetrievalQueryError(
                f"Failed to embed retrieval query for Weaviate collection "
                f"'{resolved_name}' ({type(exc).__name__}): {exc}"
            ) from exc

        collection = client.collections.get(resolved_name)
        try:
            # Hybrid search: BM25 keyword matching + vector similarity
            # with Rank-Fusion (RRF) ranking.
            # alpha=1.0 => pure vector (near_vector behaviour).
            # alpha=0.0 => pure BM25.
            # We use alpha=0.5 for equal contribution of both signals.
            response = collection.query.hybrid(
                query=normalized_query,
                vector=query_vector,
                limit=resolved_k,
                query_properties=list(BM25_PROPERTIES),
                fusion_type=HybridFusion.RANKED,
                filters=access_filter,
                return_properties=_RETURN_PROPERTIES,
                return_metadata=MetadataQuery(score=True),
                alpha=0.5,
            )
        except Exception as exc:  # noqa: BLE001 - normalize query failures
            raise RetrievalQueryError(
                f"Hybrid query against Weaviate collection "
                f"'{resolved_name}' failed ({type(exc).__name__}): {exc}"
            ) from exc
    finally:
        _close_client(client)

    documents = [
        _build_document(obj, collection_name=resolved_name)
        for obj in response.objects
    ]

    _validate_retrieved_access(documents, resolved_role)

    logger.info(
        "Retrieved %d document(s) from Weaviate collection '%s' using hybrid "
        "search (BM25 + vector, alpha=0.5).",
        len(documents),
        resolved_name,
    )
    return documents


__all__ = [
    "DEFAULT_TOP_K",
    "RetrievalAuthorizationError",
    "RetrievalConfigError",
    "RetrievalError",
    "RetrievalQueryError",
    "retrieve_documents",
]
