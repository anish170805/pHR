"""BM25 (keyword) side of hybrid retrieval.

Weaviate builds the BM25 inverted index itself at insert time; no vectorizer
is needed. ``BM25_PROPERTIES`` controls which properties are indexed and
searched, both at collection creation and at query time.
"""

from __future__ import annotations

from typing import Any

from weaviate.classes.query import MetadataQuery

BM25_PROPERTIES = ("text", "section_path")


def bm25_search(
    collection: Any,
    query: str,
    k: int,
    *,
    filters: Any,
    return_properties: list[str] | None = None,
) -> Any:
    """Keyword-only search, for checking BM25 on its own.

    ``filters`` is required so access control cannot be skipped by accident.
    """
    return collection.query.bm25(
        query=query,
        query_properties=list(BM25_PROPERTIES),
        limit=k,
        filters=filters,
        return_properties=return_properties,
        return_metadata=MetadataQuery(score=True),
    )
