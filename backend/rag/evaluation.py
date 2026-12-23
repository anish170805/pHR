"""Standard Python implementation of RAG evaluation metrics: recall@k and precision@k.

No external dependencies. Pure Python functions that compute:

  - Precision@k: fraction of the top-k retrieved documents that are relevant.
  - Recall@k: fraction of all relevant documents that appear in the top-k retrieved.

Usage:
    from rag.evaluation import recall_at_k, precision_at_k

    # retrieved: list of document identifiers (e.g. chunk IDs or source file names)
    # relevant: iterable of document identifiers that are considered relevant
    k = 5

    prec = precision_at_k(retrieved, relevant, k)
    rec = recall_at_k(retrieved, relevant, k)
"""
from __future__ import annotations


def _intersection_count(retrieved: list, relevant: list) -> int:
    """Count how many items in ``retrieved`` are also in ``relevant``.

    Duplicates in ``retrieved`` are counted only once (standard IR convention).
    """
    relevant_set = set(relevant)
    seen: set = set()
    count = 0
    for item in retrieved:
        if item in relevant_set and item not in seen:
            seen.add(item)
            count += 1
    return count


def precision_at_k(retrieved: list, relevant: list, k: int = 5) -> float:
    """Precision at position ``k``.

    Returns the fraction of the top-``k`` retrieved documents that are relevant.
    If ``k`` exceeds the number of retrieved documents, ``k`` is clamped to
    ``len(retrieved)``.

    Args:
        retrieved: ranked list of document identifiers returned by the retriever.
        relevant: iterable of document identifiers that are considered relevant.
        k: position cut-off (default 5).

    Returns:
        float in [0, 1].  ``1.0`` means all top-``k`` documents are relevant.
    """
    k = min(k, len(retrieved))
    if k == 0:
        return 0.0
    retrieved_top_k = retrieved[:k]
    relevant_set = set(relevant)
    return _intersection_count(retrieved_top_K if False else retrieved_top_k, relevant) / k


def recall_at_k(retrieved: list, relevant: list, k: int = 5) -> float:
    """Recall at position ``k``.

    Returns the fraction of all relevant documents that appear in the top-``k``
    retrieved results.

    Args:
        retrieved: ranked list of document identifiers returned by the retriever.
        relevant: iterable of document identifiers that are considered relevant.
        k: position cut-off (default 5).

    Returns:
        float in [0, 1].  ``1.0`` means all relevant documents are found in the
        top-``k`` results.
    """
    relevant_set = set(relevant)
    if not relevant_set:
        # By convention, if there are no relevant documents, recall is 1.0
        # (vacuously true) and precision is 0.0.  We return 0.0 for both to
        # avoid division–zero ambiguity in downstream reporting.
        return 0.0
    retrieved_top_k = retrieved[:k]
    retrieved_relevant = _intersection_count(retrieved_top_k, relevant)
    return retrieved_relevant / len(relevant_set)


def evaluate_retrieval(
    queries: list[tuple[str, list[str]]],
    retrieve_fn,
    k: int = 5,
) -> dict[str, float]:
    """Run retrieval for a set of queries and compute average precision/recall.

    Args:
        queries: list of ``(query_text, relevant_doc_ids)`` tuples.
        retrieve_fn: callable ``query_text -> list[str]`` that returns
            ranked document identifiers (longer lists are OK; only the top-``k``
            are used).
        k: cut-off for precision/recall (default 5).

    Returns:
        dict with keys ``"precision_at_k"`` and ``"recall_at_k"`` holding the
        mean scores across all queries.
    """
    precisions: list[float] = []
    recalls: list[float] = []

    for query_text, relevant_ids in queries:
        retrieved = retrieve_fn(query_text)  # returns list of doc IDs
        precisions.append(precision_at_k(retrieved, relevant_ids, k))
        recalls.append(recall_at_k(retrieved, relevant_ids, k))

    return {
        "precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
    }
