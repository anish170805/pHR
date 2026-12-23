"""Show what dense, BM25 and hybrid each retrieve for the same query.

Run from the project root (after ingestion):
    python backend/tests/rag/test_hybrid_compare.py
    python backend/tests/rag/test_hybrid_compare.py "your question" HR
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from weaviate.classes.query import MetadataQuery  # noqa: E402

from rag.bm25 import bm25_search  # noqa: E402
from rag.embedding import (  # noqa: E402
    _resolve_collection_name,
    connect_weaviate,
    embed_query,
    initialize_embeddings,
)
from rag.retrieval import _build_access_filter, retrieve_documents  # noqa: E402

K = 5
CANDIDATES = 20  # depth used to report each hybrid hit's dense/BM25 rank

CASES = (
    ("What is the work from home policy?", "Employee"),
    ("How many casual leave days can I take in a row?", "Employee"),
    ("helpdesk.acme.example P1 response time", "Employee"),
    ("Can I do my job from my house on some days?", "Employee"),
    ("salary bands and annual increment", "HR"),
)


def dense_and_bm25(collection, embedder, query: str, role: str, k: int):
    """Return (dense, bm25) result objects under the same access filter."""
    access = _build_access_filter(role)
    dense = collection.query.near_vector(
        near_vector=embed_query(query, embeddings=embedder),
        limit=k,
        filters=access,
        return_metadata=MetadataQuery(distance=True),
    ).objects
    keyword = bm25_search(collection, query, k, filters=access).objects
    return dense, keyword


def _line(rank: int, props: dict, note: str) -> None:
    snippet = " ".join(props.get("text", "").split())[:120]
    print(f"  {rank}. [{note}] {props.get('source_file')} | {props.get('section')}")
    print(f"     {snippet}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = CASES
    if len(sys.argv) > 1:
        role = sys.argv[2] if len(sys.argv) > 2 else "Employee"
        cases = ((sys.argv[1], role),)

    embedder = initialize_embeddings()
    client = connect_weaviate()
    try:
        collection = client.collections.get(_resolve_collection_name())
        for query, role in cases:
            dense, keyword = dense_and_bm25(
                collection, embedder, query, role, CANDIDATES
            )
            dense_rank = {o.properties["chunk_id"]: i for i, o in enumerate(dense, 1)}
            bm25_rank = {o.properties["chunk_id"]: i for i, o in enumerate(keyword, 1)}

            print(f"\n{'=' * 90}\nQUERY: {query}  (role={role})")

            print("\nDENSE (distance, lower=better)")
            for rank, obj in enumerate(dense[:K], 1):
                _line(rank, obj.properties, f"{obj.metadata.distance:.4f}")

            print("\nBM25 (score, higher=better)")
            for rank, obj in enumerate(keyword[:K], 1):
                _line(rank, obj.properties, f"{obj.metadata.score:.4f}")
            if not keyword:
                print("  no keyword match")

            print("\nHYBRID (RRF)")
            hybrid = retrieve_documents(query, K, role=role, embeddings=embedder)
            for rank, doc in enumerate(hybrid, 1):
                chunk_id = doc.metadata["chunk_id"]
                d, b = dense_rank.get(chunk_id), bm25_rank.get(chunk_id)
                source = "BOTH" if d and b else "DENSE only" if d else "BM25 only" if b else "?"
                _line(rank, {**doc.metadata, "text": doc.page_content},
                      f"{source}; dense#{d or '-'} bm25#{b or '-'}")

            top_dense = set(list(dense_rank)[:K])
            top_bm25 = set(list(bm25_rank)[:K])
            print(
                f"\nTop-{K} overlap: {len(top_dense & top_bm25)} | "
                f"dense only: {len(top_dense - top_bm25)} | "
                f"BM25 only: {len(top_bm25 - top_dense)}"
            )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
