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
import math
import os
import threading
from typing import Any, Sequence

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

_runtime_lock = threading.Lock()
_embedder_cache: tuple[object, Embeddings] | None = None
_client_cache: tuple[object, weaviate.WeaviateClient, set[str]] | None = None

DEFAULT_TOP_K = 3
# The evidence gate reads the best cosine over this many candidates, so the
# accept/reject decision does not change with the caller's k.
GATE_CANDIDATES = 20
# Calibrated on 12 answerable + 10 unanswerable queries at k=5:
# alpha=0.7 best cosine answerable min=0.4385, unanswerable max=0.3898.
DEFAULT_MIN_SIMILARITY = 0.35
DEFAULT_HYBRID_ALPHA = 0.7
_MIN_SIMILARITY_ENV = "RETRIEVAL_MIN_SIMILARITY"
_HYBRID_ALPHA_ENV = "RETRIEVAL_HYBRID_ALPHA"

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


def _resolve_min_similarity(min_similarity: float | None) -> float:
    raw: Any = min_similarity
    if raw is None:
        env_value = os.environ.get(_MIN_SIMILARITY_ENV, "").strip()
        if env_value:
            try:
                raw = float(env_value)
            except ValueError as exc:
                raise RetrievalConfigError(
                    f"{_MIN_SIMILARITY_ENV} must be a number between -1 and 1."
                ) from exc
        else:
            raw = DEFAULT_MIN_SIMILARITY
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(float(raw))
        or not -1.0 <= float(raw) <= 1.0
    ):
        raise RetrievalConfigError(
            "'min_similarity' must be a finite number between -1 and 1."
        )
    return float(raw)


def _resolve_hybrid_alpha(alpha: float | None) -> float:
    raw: Any = alpha
    if raw is None:
        env_value = os.environ.get(_HYBRID_ALPHA_ENV, "").strip()
        if env_value:
            try:
                raw = float(env_value)
            except ValueError as exc:
                raise RetrievalConfigError(
                    f"{_HYBRID_ALPHA_ENV} must be a number between 0 and 1."
                ) from exc
        else:
            raw = DEFAULT_HYBRID_ALPHA
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(float(raw))
        or not 0.0 <= float(raw) <= 1.0
    ):
        raise RetrievalConfigError("'alpha' must be a finite number between 0 and 1.")
    return float(raw)


def _extract_vector(vector: Any) -> list[float] | None:
    """Extract the default dense vector from a Weaviate object's vector field."""
    if isinstance(vector, dict):
        if "default" in vector:
            vector = vector["default"]
        elif vector:
            vector = next(iter(vector.values()))
        else:
            return None
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
        return None
    if vector and isinstance(vector[0], (list, tuple)):
        nested = _extract_vector(vector[0])
        return nested
    try:
        values = [float(value) for value in vector]
    except (TypeError, ValueError):
        return None
    if not values or not all(math.isfinite(value) for value in values):
        return None
    return values


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float | None:
    """Return cosine similarity between two dense vectors, or None if invalid."""
    if len(left) != len(right) or not left:
        return None
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    return dot / (left_norm * right_norm)


def _dense_similarity(obj: Any, query_vector: Sequence[float]) -> float | None:
    vector = _extract_vector(getattr(obj, "vector", None))
    if vector is not None:
        similarity = cosine_similarity(query_vector, vector)
        if similarity is not None:
            return similarity
    # Fallback for responses that expose cosine distance but not vectors.
    distance = getattr(getattr(obj, "metadata", None), "distance", None)
    if (
        isinstance(distance, (int, float))
        and not isinstance(distance, bool)
        and math.isfinite(float(distance))
    ):
        return 1.0 - float(distance)
    return None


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


def _get_embedder(embeddings: Embeddings | None) -> Embeddings:
    if embeddings is not None:
        return embeddings
    global _embedder_cache
    with _runtime_lock:
        # Include the provider function identity so tests monkeypatching the
        # initializer never receive a stale cached client.
        if _embedder_cache is None or _embedder_cache[0] is not initialize_embeddings:
            _embedder_cache = (initialize_embeddings, initialize_embeddings())
        return _embedder_cache[1]


def _get_weaviate_client() -> weaviate.WeaviateClient:
    global _client_cache
    stale: weaviate.WeaviateClient | None = None
    with _runtime_lock:
        if (
            _client_cache is None
            or _client_cache[0] is not connect_weaviate
        ):
            if _client_cache is not None:
                stale = _client_cache[1]
            client = connect_weaviate()
            _client_cache = (connect_weaviate, client, set())
        else:
            client = _client_cache[1]
    if stale is not None:
        _close_client(stale)
    return client


def _ensure_collection_validated(
    client: weaviate.WeaviateClient,
    collection_name: str,
) -> None:
    with _runtime_lock:
        if _client_cache is None or _client_cache[1] is not client:
            _validate_collection_exists(client, collection_name)
            return
        validated = _client_cache[2]
        if collection_name in validated:
            return
        _validate_collection_exists(client, collection_name)
        validated.add(collection_name)


def warmup_retrieval(collection_name: str | None = None) -> None:
    """Initialize reusable RAG resources and validate the collection once."""
    resolved_name = _resolve_collection_name(collection_name)
    _get_embedder(None)
    client = _get_weaviate_client()
    _ensure_collection_validated(client, resolved_name)


def close_retrieval_resources() -> None:
    """Close the shared Weaviate client and clear cached RAG resources."""
    global _embedder_cache, _client_cache
    with _runtime_lock:
        client = _client_cache[1] if _client_cache is not None else None
        _embedder_cache = None
        _client_cache = None
    if client is not None:
        _close_client(client)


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


def _build_document(
    obj: Any,
    *,
    collection_name: str,
    query_vector: Sequence[float] | None = None,
) -> LangChainDocument:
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
    if query_vector is not None:
        similarity = _dense_similarity(obj, query_vector)
        if similarity is not None:
            metadata["cosine_similarity"] = similarity

    return LangChainDocument(page_content=text, metadata=metadata)


def retrieve_documents(
    query: str,
    k: int = DEFAULT_TOP_K,
    *,
    role: str,
    min_similarity: float | None = None,
    alpha: float | None = None,
    embeddings: Embeddings | None = None,
    collection_name: str | None = None,
) -> list[LangChainDocument]:
    """Retrieve the top-k authorized documents most similar to ``query``.

Hybrid search combines BM25 keyword matching with dense vector similarity,
ranked by Rank-Fusion (RRF).  Only ``active`` chunks whose ``allowed_roles``
contain the caller's role are eligible. Chunks are also filtered by dense
cosine similarity against the query vector so irrelevant results are not
returned as policy evidence.

Args:
    query: Natural-language user query (used for BM25 keyword matching).
    k: Number of documents to return (default: 3).
    role: Caller role resolved from trusted auth state. Only active chunks
        whose ``allowed_roles`` include this role are eligible.
    min_similarity: Minimum best dense cosine similarity in [-1, 1] for the
        query's gate candidates (at least 20). Defaults to ``RETRIEVAL_MIN_SIMILARITY`` or
        0.35. Pass -1.0 to disable filtering.
    alpha: Weaviate hybrid weighting in [0, 1] (1.0 = vector only, 0.0 = BM25
        only). Defaults to ``RETRIEVAL_HYBRID_ALPHA`` or 0.7.
    embeddings: Optional pre-initialized embedding model from
        ``embedding.initialize_embeddings``. When omitted, the existing
        embedding configuration is initialized.
    collection_name: Optional collection override. Defaults to
        ``WEAVIATE_COLLECTION`` or ``phr_policies``.

Returns:
    LangChain ``Document`` objects ordered by hybrid similarity (closest
    first), preserving the policy metadata stored in Weaviate. Each
    document's metadata includes ``rrf_score`` (rank-fusion score) and
    ``cosine_similarity`` (dense cosine similarity) when available.
    Returns an empty list when nothing meets the relevance threshold.

Raises:
    RetrievalError: If the query or ``k`` is invalid.
    RetrievalAuthorizationError: If ``role`` is missing or unrecognized.
    RetrievalConfigError: If the collection is missing or threshold invalid.
    RetrievalQueryError: If the embedding or Weaviate query fails, or if
        a retrieved chunk fails the authorization post-check.
"""
    normalized_query = _validate_query(query)
    resolved_k = _validate_k(k)
    resolved_role = _validate_role(role)
    resolved_min_similarity = _resolve_min_similarity(min_similarity)
    resolved_alpha = _resolve_hybrid_alpha(alpha)
    resolved_name = _resolve_collection_name(collection_name)
    embedder = _get_embedder(embeddings)
    access_filter = _build_access_filter(resolved_role)

    client = _get_weaviate_client()
    _ensure_collection_validated(client, resolved_name)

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
        response = collection.query.hybrid(
            query=normalized_query,
            vector=query_vector,
            limit=max(resolved_k, GATE_CANDIDATES),
            query_properties=list(BM25_PROPERTIES),
            fusion_type=HybridFusion.RANKED,
            filters=access_filter,
            return_properties=_RETURN_PROPERTIES,
            return_metadata=MetadataQuery(score=True, distance=True),
            include_vector=True,
            alpha=resolved_alpha,
        )
    except Exception as exc:  # noqa: BLE001 - normalize query failures
        raise RetrievalQueryError(
            f"Hybrid query against Weaviate collection "
            f"'{resolved_name}' failed ({type(exc).__name__}): {exc}"
        ) from exc

    all_documents = [
        _build_document(
            obj,
            collection_name=resolved_name,
            query_vector=query_vector,
        )
        for obj in response.objects
    ]

    _validate_retrieved_access(all_documents, resolved_role)

    best_cosine = max(
        (
            float(
                document.metadata.get("cosine_similarity", 1.0)
                if document.metadata.get("cosine_similarity") is not None
                else 1.0
            )
            for document in all_documents
        ),
        default=-1.0,
    )
    documents = (
        all_documents[:resolved_k] if best_cosine >= resolved_min_similarity else []
    )

    logger.info(
        "Retrieved %d/%d document(s) from Weaviate collection '%s' using hybrid "
        "search (BM25 + vector, alpha=%.2f, best_cosine=%.4f, "
        "min_similarity=%.2f).",
        len(documents),
        len(all_documents),
        resolved_name,
        resolved_alpha,
        best_cosine,
        resolved_min_similarity,
    )
    return documents


__all__ = [
    "DEFAULT_HYBRID_ALPHA",
    "DEFAULT_MIN_SIMILARITY",
    "DEFAULT_TOP_K",
    "GATE_CANDIDATES",
    "RetrievalAuthorizationError",
    "RetrievalConfigError",
    "RetrievalError",
    "RetrievalQueryError",
    "cosine_similarity",
    "retrieve_documents",
]
