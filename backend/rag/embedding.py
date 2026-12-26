"""Embedding and vector-storage stage for the pHR RAG pipeline.

Consumes text chunks produced by ``chunking.py``, generates dense embeddings
with Cohere behind LangChain's ``Embeddings`` interface, and stores the chunks
and vectors in a Weaviate Cloud collection using ``WeaviateVectorStore``.

The module does not load or split documents itself; callers pass already
generated chunks from ``chunking.chunk_documents(...)`` (either the full
``{documents, chunks}`` result, a list of chunk records, or LangChain
``Document`` objects).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Union

import cohere
import weaviate
from dotenv import load_dotenv
from langchain_core.documents import Document as LangChainDocument
from langchain_core.embeddings import Embeddings
from langchain_weaviate import WeaviateVectorStore
from weaviate.classes.config import (
    Configure,
    DataType,
    Property,
    Tokenization,
    VectorDistances,
)
from weaviate.classes.query import Filter
from weaviate.classes.init import Auth
from weaviate.exceptions import WeaviateBaseError

try:  # Support both package imports and direct script execution.
    from .bm25 import BM25_PROPERTIES
except ImportError:  # pragma: no cover - exercised when running as a script
    from bm25 import BM25_PROPERTIES  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

# Load the project-root .env before reading configuration. load_dotenv does not
# overwrite values already set in the process environment.
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
if _ENV_PATH.is_file():
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
else:
    load_dotenv(override=False)

DEFAULT_EMBEDDING_MODEL = "embed-v5.0-fast"
DEFAULT_EMBEDDING_DIMENSIONS = 1024
SUPPORTED_DIMENSIONS = (256, 512, 768, 1024, 1536, 2048)

# Cohere's embed endpoint accepts up to 96 texts per request.
_MAX_BATCH_TEXTS = 96
DEFAULT_COLLECTION_NAME = "phr_policies"
DEFAULT_TEXT_KEY = "text"
DEFAULT_CHUNKS_PATH = Path(__file__).with_name("chunks.json")

# Deterministic object IDs derived from chunk_id (schema.md §2).
_OBJECT_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "phr/objects")

# Collection schema from context/schema.md §2. The last flag marks properties
# that must be filterable (e.g. status + allowed_roles authorization filters).
_COLLECTION_PROPERTIES: tuple[tuple[str, DataType, bool], ...] = (
    ("chunk_id", DataType.TEXT, False),
    ("document_id", DataType.TEXT, True),
    ("document_title", DataType.TEXT, False),
    ("department", DataType.TEXT, True),
    ("category", DataType.TEXT, False),
    ("section", DataType.TEXT, False),
    ("section_path", DataType.TEXT, False),
    ("source_file", DataType.TEXT, False),
    ("version", DataType.TEXT, False),
    ("effective_date", DataType.TEXT, False),
    ("last_reviewed", DataType.TEXT, False),
    ("status", DataType.TEXT, True),
    ("chunk_index", DataType.INT, False),
    ("content_hash", DataType.TEXT, False),
    ("allowed_roles", DataType.TEXT_ARRAY, True),
    ("text", DataType.TEXT, False),
)
_PROPERTY_NAMES = tuple(name for name, _, _ in _COLLECTION_PROPERTIES)
# Categorical values matched whole. WORD tokenization drops "IT" as a stopword.
_FIELD_TOKENIZED = frozenset({"allowed_roles"})
_METADATA_ATTRIBUTES = tuple(
    name for name in _PROPERTY_NAMES if name != DEFAULT_TEXT_KEY
)


class EmbeddingError(RuntimeError):
    """Base error for the embedding and vector-storage stage."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when required configuration or credentials are missing/invalid."""


class EmbeddingGenerationError(EmbeddingError):
    """Raised when Cohere fails to generate embeddings."""


class WeaviateConnectionError(EmbeddingError):
    """Raised when a Weaviate Cloud connection cannot be established."""


class WeaviateSchemaError(EmbeddingError):
    """Raised when the target collection is missing or incompatible."""


class VectorStoreError(EmbeddingError):
    """Raised when chunks cannot be inserted into the vector store."""


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise EmbeddingConfigError(
            f"Missing required environment variable '{name}'. "
            "Set it in the project .env file."
        )
    return value


def _resolve_collection_name(collection_name: str | None = None) -> str:
    name = (
        collection_name
        or os.environ.get("WEAVIATE_COLLECTION")
        or DEFAULT_COLLECTION_NAME
    )
    name = str(name).strip()
    if not name:
        raise EmbeddingConfigError("Weaviate collection name must not be empty.")
    return name


def _resolve_model_name(model: str | None = None) -> str:
    name = (model or os.environ.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL)
    name = str(name).strip()
    if not name.startswith("embed-"):
        raise EmbeddingConfigError(
            f"EMBEDDING_MODEL must be a Cohere embedding model, got '{name}'. "
            f"Set EMBEDDING_MODEL={DEFAULT_EMBEDDING_MODEL} in .env."
        )
    return name


def _resolve_dimensions(dimensions: int | None = None) -> int:
    raw: Any = dimensions
    if raw is None:
        raw = os.environ.get("EMBEDDING_DIMENSIONS", "").strip()
        if not raw:
            return DEFAULT_EMBEDDING_DIMENSIONS
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise EmbeddingConfigError(
            f"EMBEDDING_DIMENSIONS must be a positive integer, got {raw!r}."
        ) from exc
    if value not in SUPPORTED_DIMENSIONS:
        raise EmbeddingConfigError(
            f"EMBEDDING_DIMENSIONS must be one of {SUPPORTED_DIMENSIONS}, got {value}."
        )
    return value


class CohereEmbeddings(Embeddings):
    """Cohere embeddings behind LangChain's ``Embeddings`` interface."""

    def __init__(
        self,
        api_key: str,
        model: str,
        output_dimensionality: int,
    ) -> None:
        self.model = model
        self.output_dimensionality = output_dimensionality
        self._client = cohere.ClientV2(api_key=api_key)

    def _request(self, texts: list[str], input_type: str) -> list[list[float]]:
        response = self._client.embed(
            texts=texts,
            model=self.model,
            input_type=input_type,
            output_dimension=self.output_dimensionality,
            embedding_types=["float"],
        )
        vectors = getattr(response.embeddings, "float", None)
        if vectors is None:
            raise EmbeddingGenerationError(
                "Cohere response did not include float embeddings."
            )
        return [list(vector) for vector in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _MAX_BATCH_TEXTS):
            batch = texts[start : start + _MAX_BATCH_TEXTS]
            vectors.extend(self._request(batch, "search_document"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._request([text], "search_query")[0]


def initialize_embeddings(
    model: str | None = None,
    dimensions: int | None = None,
) -> CohereEmbeddings:
    """Initialize and return the Cohere embedding model."""
    api_key = _require_env("COHERE_API_KEY")
    model_name = _resolve_model_name(model)
    output_dimensionality = _resolve_dimensions(dimensions)

    try:
        return CohereEmbeddings(
            api_key=api_key,
            model=model_name,
            output_dimensionality=output_dimensionality,
        )
    except Exception as exc:  # noqa: BLE001 - normalize provider/init errors
        raise EmbeddingConfigError(
            f"Failed to initialize Cohere embedding model '{model_name}'. "
            f"Check COHERE_API_KEY and embedding configuration ({type(exc).__name__})."
        ) from exc


def connect_weaviate() -> weaviate.WeaviateClient:
    """Connect to Weaviate Cloud, verify readiness, and return the client."""
    cluster_url = _require_env("WEAVIATE_URL")
    api_key = _require_env("WEAVIATE_API_KEY")

    client: weaviate.WeaviateClient | None = None
    try:
        client = weaviate.connect_to_weaviate_cloud(
            cluster_url=cluster_url,
            auth_credentials=Auth.api_key(api_key),
        )
        if not client.is_ready():
            raise WeaviateConnectionError(
                "Connected to Weaviate Cloud, but the cluster is not ready."
            ) from ConnectionError("cluster not ready")  # transient
        return client
    except WeaviateConnectionError:
        if client is not None:
            _safe_close(client)
        raise
    except Exception as exc:  # noqa: BLE001 - normalize client connection errors
        if client is not None:
            _safe_close(client)
        raise WeaviateConnectionError(
            "Failed to connect to Weaviate Cloud. "
            f"Check WEAVIATE_URL and WEAVIATE_API_KEY ({type(exc).__name__})."
        ) from exc


def _safe_close(client: weaviate.WeaviateClient) -> None:
    try:
        client.close()
    except Exception:  # noqa: BLE001 - cleanup must not mask the root error
        logger.debug("Failed to close Weaviate client cleanly.", exc_info=True)


def _schema_properties() -> list[Property]:
    properties: list[Property] = []
    for name, data_type, filterable in _COLLECTION_PROPERTIES:
        kwargs: dict[str, Any] = {}
        if filterable:
            kwargs["index_filterable"] = True
        if data_type in (DataType.TEXT, DataType.TEXT_ARRAY):
            kwargs["index_searchable"] = name in BM25_PROPERTIES
        if name in _FIELD_TOKENIZED:
            kwargs["tokenization"] = Tokenization.FIELD
        properties.append(Property(name=name, data_type=data_type, **kwargs))
    return properties


def _validate_collection_config(collection: Any, collection_name: str) -> None:
    """Ensure an existing collection uses self-provided vectors and our schema."""
    config = collection.config.get(simple=False)

    vector_config = getattr(config, "vector_config", None) or {}
    default_vector = (
        vector_config.get("default") if isinstance(vector_config, dict) else None
    )
    if default_vector is None:
        raise WeaviateSchemaError(
            f"Existing Weaviate collection '{collection_name}' does not define "
            "the default vector required by WeaviateVectorStore."
        )

    vectorizer_config = getattr(default_vector, "vectorizer", None)
    vectorizer = getattr(vectorizer_config, "vectorizer", vectorizer_config)
    vectorizer_value = getattr(vectorizer, "value", vectorizer)
    if str(vectorizer_value).lower() != "none":
        raise WeaviateSchemaError(
            f"Existing Weaviate collection '{collection_name}' uses vectorizer "
            f"'{vectorizer_value}', but externally supplied vectors are "
            "required (vectorizer must be 'none')."
        )

    index_config = getattr(default_vector, "vector_index_config", None)
    distance = getattr(index_config, "distance_metric", None)
    if str(getattr(distance, "value", distance)).lower() != "cosine":
        raise WeaviateSchemaError(
            f"Existing Weaviate collection '{collection_name}' must use cosine "
            f"distance, not '{distance}'."
        )

    existing_properties = {
        prop.name: prop for prop in (getattr(config, "properties", None) or [])
    }
    missing = [name for name in _PROPERTY_NAMES if name not in existing_properties]
    if missing:
        raise WeaviateSchemaError(
            f"Existing Weaviate collection '{collection_name}' is missing required "
            f"propert{'y' if len(missing) == 1 else 'ies'}: {', '.join(missing)}."
        )

    expected_types = {name: data_type for name, data_type, _ in _COLLECTION_PROPERTIES}
    mismatched = []
    for name, expected in expected_types.items():
        actual = existing_properties[name].data_type
        if actual != expected:
            mismatched.append(f"{name} ({actual} != {expected})")
    if mismatched:
        raise WeaviateSchemaError(
            f"Existing Weaviate collection '{collection_name}' has incompatible "
            f"property types: {', '.join(mismatched)}."
        )

    for name in _FIELD_TOKENIZED:
        tokenization = getattr(existing_properties[name], "tokenization", None)
        if tokenization != Tokenization.FIELD:
            raise WeaviateSchemaError(
                f"Existing Weaviate collection '{collection_name}' must use field "
                f"tokenization for '{name}'. Ingest into a new collection."
            )


def _ensure_collection(
    client: weaviate.WeaviateClient,
    collection_name: str,
) -> None:
    try:
        if client.collections.exists(collection_name):
            _validate_collection_config(
                client.collections.get(collection_name), collection_name
            )
            return

        # Dense vectors are supplied by us; BM25 needs no vectorizer.
        client.collections.create(
            name=collection_name,
            vector_config=Configure.Vectors.self_provided(
                vector_index_config=Configure.VectorIndex.hfresh(
                    distance_metric=VectorDistances.COSINE
                )
            ),
            properties=_schema_properties(),
        )

        logger.info("Created Weaviate collection '%s'.", collection_name)
    except WeaviateSchemaError:
        raise
    except WeaviateBaseError as exc:
        raise WeaviateSchemaError(
            f"Failed to prepare Weaviate collection '{collection_name}': {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - normalize config/client errors
        raise WeaviateSchemaError(
            f"Failed to prepare Weaviate collection '{collection_name}' "
            f"({type(exc).__name__})."
        ) from exc


def get_vectorstore(
    client: weaviate.WeaviateClient,
    embeddings: Embeddings,
    collection_name: str | None = None,
) -> WeaviateVectorStore:
    """Return a LangChain vector store connected to the configured collection.

    Missing collections are created with externally supplied vectors
    (vectorizer ``none``) and the schema from ``context/schema.md``. Existing
    collections are reused after validating vectorizer and property types.
    """
    if client is None:
        raise EmbeddingError("A connected Weaviate client is required.")
    if embeddings is None:
        raise EmbeddingError("An embedding model is required.")

    resolved_name = _resolve_collection_name(collection_name)
    _ensure_collection(client, resolved_name)
    return WeaviateVectorStore(
        client=client,
        index_name=resolved_name,
        text_key=DEFAULT_TEXT_KEY,
        embedding=embeddings,
        attributes=list(_METADATA_ATTRIBUTES),
    )


def _build_langchain_document(
    item: Any,
    index: int,
) -> LangChainDocument:
    if isinstance(item, LangChainDocument):
        text = item.page_content
        metadata = dict(item.metadata or {})
    elif isinstance(item, Mapping):
        raw_text = item.get("text")
        if raw_text is None:
            raw_text = item.get("page_content")
        text = raw_text
        if isinstance(item.get("metadata"), Mapping):
            metadata = dict(item["metadata"])
            metadata.update(
                {
                    key: value
                    for key, value in item.items()
                    if key not in ("text", "page_content", "metadata")
                }
            )
        else:
            metadata = {
                key: value
                for key, value in item.items()
                if key not in ("text", "page_content")
            }
    else:
        raise EmbeddingError(
            f"Invalid chunk at index {index}: expected a mapping or LangChain "
            f"Document, got {type(item).__name__}."
        )

    if not isinstance(text, str) or not text.strip():
        raise EmbeddingError(
            f"Invalid chunk at index {index}: 'text' must be a non-empty string."
        )
    text = text.strip()

    chunk_id = metadata.get("chunk_id")
    if chunk_id is None or not str(chunk_id).strip():
        seed = metadata.get("content_hash") or hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"phr/chunk:{seed}"))
    metadata["chunk_id"] = str(chunk_id).strip()

    return LangChainDocument(page_content=text, metadata=metadata)


def chunks_to_documents(chunks: Any) -> list[LangChainDocument]:
    """Convert chunking output into LangChain Documents.

    Accepts the ``{documents, chunks}`` result from ``chunk_documents``, a
    ``{"chunks": [...]}`` JSON payload, a list of chunk records, or LangChain
    Documents. Chunk metadata is preserved; ``text`` (or ``page_content``)
    becomes the document content.
    """
    if chunks is None:
        raise EmbeddingError("Chunks input must not be None.")

    if isinstance(chunks, Mapping):
        if "chunks" in chunks:
            items = chunks["chunks"]
        elif "text" in chunks or "page_content" in chunks:
            items = [chunks]
        else:
            raise EmbeddingError(
                "Chunk mapping must contain a 'chunks' list or a 'text' field."
            )
    else:
        items = chunks

    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        raise EmbeddingError(
            "Chunks must be an iterable of chunk mappings or LangChain Documents."
        )

    documents = [_build_langchain_document(item, index) for index, item in enumerate(items)]

    seen: dict[str, str] = {}
    for document in documents:
        chunk_id = document.metadata["chunk_id"]
        if chunk_id in seen:
            raise EmbeddingError(
                f"Duplicate chunk_id '{chunk_id}' in input; refusing to overwrite."
            )
        seen[chunk_id] = document.page_content
    return documents


def _object_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_OBJECT_ID_NAMESPACE, chunk_id))


def _validate_vector(vector: Any, *, label: str) -> list[float]:
    if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes)):
        raise EmbeddingGenerationError(
            f"Cohere returned an invalid embedding for {label}."
        )
    if not vector:
        raise EmbeddingGenerationError(
            f"Cohere returned an empty embedding vector for {label}."
        )
    result: list[float] = []
    for value in vector:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise EmbeddingGenerationError(
                f"Cohere returned a non-numeric embedding value for {label}."
            ) from exc
        if not math.isfinite(number):
            raise EmbeddingGenerationError(
                f"Cohere returned a non-finite embedding value for {label}."
            )
        result.append(number)
    return result


def _check_dimensions(
    vectors: list[list[float]],
    embeddings: Embeddings,
) -> list[list[float]]:
    expected = getattr(embeddings, "output_dimensionality", None)
    if expected is not None:
        for index, vector in enumerate(vectors):
            if len(vector) != expected:
                raise EmbeddingGenerationError(
                    f"Embedding dimension mismatch at index {index}: expected "
                    f"{expected}, got {len(vector)}."
                )
    return vectors


def embed_texts(
    texts: Iterable[str],
    embeddings: Embeddings | None = None,
) -> list[list[float]]:
    """Generate dense embeddings for a batch of texts.

    Empty input returns an empty list without calling the API.
    """
    text_list = list(texts)
    if not text_list:
        return []

    for index, text in enumerate(text_list):
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError(
                f"Cannot embed text at index {index}: expected a non-empty string."
            )

    embedder = embeddings or initialize_embeddings()
    try:
        raw_vectors = embedder.embed_documents(text_list)
    except EmbeddingGenerationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize provider errors
        raise EmbeddingGenerationError(
            f"Cohere embedding request failed ({type(exc).__name__}): {exc}"
        ) from exc

    if not isinstance(raw_vectors, list) or len(raw_vectors) != len(text_list):
        raise EmbeddingGenerationError(
            "Cohere returned an unexpected number of embeddings "
            f"(expected {len(text_list)})."
        )

    vectors = [
        _validate_vector(vector, label=f"document {index}")
        for index, vector in enumerate(raw_vectors)
    ]
    return _check_dimensions(vectors, embedder)


def embed_query(
    query: str,
    embeddings: Embeddings | None = None,
) -> list[float]:
    """Generate a dense embedding for a single search query."""
    if not isinstance(query, str) or not query.strip():
        raise EmbeddingError("Cannot embed an empty query.")

    embedder = embeddings or initialize_embeddings()
    try:
        raw_vector = embedder.embed_query(query)
    except EmbeddingGenerationError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize provider errors
        raise EmbeddingGenerationError(
            f"Cohere query embedding request failed ({type(exc).__name__}): {exc}"
        ) from exc

    vector = _validate_vector(raw_vector, label="query")
    return _check_dimensions([vector], embedder)[0]


def _batch_failures(client: weaviate.WeaviateClient) -> list[Any]:
    try:
        failures = client.batch.failed_objects
    except Exception:  # noqa: BLE001 - best effort failure inspection
        return []
    return list(failures or [])


def _delete_stale_chunks(
    client: weaviate.WeaviateClient,
    collection_name: str,
    documents: list[LangChainDocument],
    keep_ids: set[str],
) -> int:
    """Remove leftover chunks of re-ingested documents (e.g. after an edit)."""
    collection = client.collections.get(collection_name)
    document_ids = {doc.metadata.get("document_id") for doc in documents} - {None}
    deleted = 0
    for document_id in document_ids:
        found = collection.query.fetch_objects(
            filters=Filter.by_property("document_id").equal(document_id),
            limit=1000,
        )
        for item in found.objects:
            # The text filter matches tokens, so confirm the exact ID.
            if (
                item.properties.get("document_id") == document_id
                and str(item.uuid) not in keep_ids
            ):
                collection.data.delete_by_id(item.uuid)
                deleted += 1
    return deleted


def store_embeddings(
    chunks: Any,
    *,
    embeddings: Embeddings | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    """Embed chunks and store them in Weaviate Cloud via LangChain.

    Args:
        chunks: Output from ``chunking.chunk_documents`` (full result dict,
            chunk list, or LangChain Documents).
        embeddings: Optional pre-initialized embedding model (reused for
            consistent ingestion/retrieval configuration).
        collection_name: Optional collection override. Defaults to
            ``WEAVIATE_COLLECTION`` or ``phr_policies``.

    Returns:
        Summary dictionary with collection name, model/dimensions, and the
        stored object/chunk IDs.
    """
    resolved_name = _resolve_collection_name(collection_name)
    documents = chunks_to_documents(chunks)

    model_name = getattr(embeddings, "model", None) if embeddings is not None else None
    dimensions = (
        getattr(embeddings, "output_dimensionality", None)
        if embeddings is not None
        else None
    )

    if not documents:
        return {
            "collection": resolved_name,
            "embedding_model": _resolve_model_name(model_name),
            "embedding_dimensions": _resolve_dimensions(dimensions),
            "stored_count": 0,
            "object_ids": [],
            "chunk_ids": [],
        }

    embedder = embeddings or initialize_embeddings()
    model_name = getattr(embedder, "model", None)
    dimensions = getattr(embedder, "output_dimensionality", None)

    client = connect_weaviate()
    try:
        vectorstore = get_vectorstore(client, embedder, collection_name=resolved_name)
        chunk_ids = [doc.metadata["chunk_id"] for doc in documents]
        object_ids = [_object_id(chunk_id) for chunk_id in chunk_ids]

        try:
            stored_ids = vectorstore.add_documents(documents, ids=object_ids)
        except cohere.core.api_error.ApiError as exc:
            raise EmbeddingGenerationError(
                f"Cohere embedding request failed while storing chunks: {exc}"
            ) from exc
        except WeaviateBaseError as exc:
            raise VectorStoreError(
                f"Failed to insert chunks into Weaviate collection "
                f"'{resolved_name}': {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - normalize storage errors
            raise VectorStoreError(
                f"Failed to embed/store chunks in Weaviate collection "
                f"'{resolved_name}' ({type(exc).__name__}): {exc}"
            ) from exc

        failures = _batch_failures(client)
        if failures:
            first = failures[0]
            reason = getattr(first, "message", str(first))
            raise VectorStoreError(
                f"Weaviate reported {len(failures)} failed insertion(s) in "
                f"collection '{resolved_name}': {reason}"
            )

        # Only after a fully successful insert, so a failure never loses data.
        deleted = _delete_stale_chunks(
            client, resolved_name, documents, set(object_ids)
        )
        if deleted:
            logger.info("Deleted %d stale chunk(s).", deleted)

        logger.info(
            "Stored %d chunk(s) in Weaviate collection '%s'.",
            len(stored_ids),
            resolved_name,
        )
        return {
            "collection": resolved_name,
            "embedding_model": model_name,
            "embedding_dimensions": dimensions,
            "stored_count": len(stored_ids),
            "object_ids": stored_ids,
            "chunk_ids": chunk_ids,
        }
    finally:
        _safe_close(client)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Embed chunks and store them in Weaviate Cloud."
    )
    parser.add_argument(
        "chunks",
        nargs="?",
        default=str(DEFAULT_CHUNKS_PATH),
        help=f"Chunk JSON file produced by chunking.py (default: {DEFAULT_CHUNKS_PATH}).",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Weaviate collection name (default: WEAVIATE_COLLECTION or phr_policies).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Cohere embedding model (default: {DEFAULT_EMBEDDING_MODEL}).",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        default=None,
        help=f"Embedding dimensions (default: {DEFAULT_EMBEDDING_DIMENSIONS}).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        chunks_path = Path(args.chunks).expanduser()
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        embeddings = initialize_embeddings(
            model=args.model,
            dimensions=args.dimensions,
        )
        result = store_embeddings(
            payload,
            embeddings=embeddings,
            collection_name=args.collection,
        )
        logger.info(
            "Embedding complete: %d chunk(s) stored in '%s'.",
            result["stored_count"],
            result["collection"],
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports cleanly
        logger.error("Embedding failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CHUNKS_PATH",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_EMBEDDING_DIMENSIONS",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_TEXT_KEY",
    "EmbeddingConfigError",
    "EmbeddingError",
    "EmbeddingGenerationError",
    "VectorStoreError",
    "WeaviateConnectionError",
    "WeaviateSchemaError",
    "chunks_to_documents",
    "connect_weaviate",
    "embed_query",
    "embed_texts",
    "get_vectorstore",
    "initialize_embeddings",
    "store_embeddings",
]
