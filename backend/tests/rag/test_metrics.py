"""Precision@k and Recall@k for dense, BM25 and hybrid retrieval.

Precision@k = relevant chunks in top-k / k.
Recall@k    = relevant documents found in top-k / all relevant documents.

Run from the project root:
    python backend/tests/rag/test_metrics.py        # k=5
    python backend/tests/rag/test_metrics.py 3
"""

from __future__ import annotations

import sys

from test_hybrid_compare import dense_and_bm25  # also puts backend on sys.path

from rag.embedding import (
    _resolve_collection_name,
    connect_weaviate,
    initialize_embeddings,
)
from rag.retrieval import retrieve_documents

LEAVE = "hr/leave_policy.pdf"
ATTENDANCE = "hr/attendance_policy.pdf"
WFH = "hr/work_from_home_policy.pdf"
PAYROLL = "hr/payroll_policy.pdf"
EXPENSE = "hr/expense_reimbursement_policy.pdf"
ONBOARDING = "hr/onboarding_policy.pdf"
EXIT = "hr/exit_policy.pdf"
SECURITY = "it/it_security_policy.pdf"
SUPPORT = "it/it_support_policy.pdf"
HARDWARE = "it/hardware_policy.pdf"

# (query, role, relevant source files). Labels come from policy_master_spec.pdf;
# correct them if a policy states the answer elsewhere.
CASES = (
    ("How many earned leave days can be carried forward?", "Employee", {LEAVE}),
    ("What happens if I log in late more than three times a month?", "Employee", {ATTENDANCE}),
    ("Which days must I be in the office?", "Employee", {WFH}),
    ("When is salary credited?", "Employee", {PAYROLL}),
    ("What is the daily meal expense limit?", "Employee", {EXPENSE}),
    ("How long is the probation period?", "Employee", {ONBOARDING}),
    ("What is the notice period for a confirmed employee?", "Employee", {EXIT}),
    ("What are the password requirements?", "Employee", {SECURITY}),
    ("What is the response time for a P1 ticket?", "Employee", {SUPPORT}),
    ("How often are laptops replaced?", "Employee", {HARDWARE}),
    ("I lost my laptop, what should I do?", "Employee", {SECURITY, HARDWARE}),
    ("Can I take leave during my notice period?", "Employee", {LEAVE, EXIT}),
)


def score(files: list[str], relevant: set[str], k: int) -> tuple[float, float]:
    top = files[:k]
    precision = sum(f in relevant for f in top) / k
    recall = len(relevant & set(top)) / len(relevant)
    return precision, recall


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    methods = ("dense", "bm25", "hybrid")
    totals = {m: [0.0, 0.0] for m in methods}

    embedder = initialize_embeddings()
    client = connect_weaviate()
    try:
        collection = client.collections.get(_resolve_collection_name())
        for query, role, relevant in CASES:
            dense, keyword = dense_and_bm25(collection, embedder, query, role, k)
            hybrid = retrieve_documents(query, k, role=role, embeddings=embedder)
            results = {
                "dense": [o.properties["source_file"] for o in dense],
                "bm25": [o.properties["source_file"] for o in keyword],
                "hybrid": [d.metadata["source_file"] for d in hybrid],
            }
            print(f"\n{query}")
            for method in methods:
                precision, recall = score(results[method], relevant, k)
                totals[method][0] += precision
                totals[method][1] += recall
                print(f"  {method:<7} P@{k}={precision:.2f}  R@{k}={recall:.2f}")
                if method == "hybrid" and recall < 1:
                    print(f"          missed: {sorted(relevant - set(results[method]))}")
    finally:
        client.close()

    print(f"\nMEAN over {len(CASES)} queries")
    for method, (precision, recall) in totals.items():
        print(
            f"  {method:<7} P@{k}={precision / len(CASES):.2f}  "
            f"R@{k}={recall / len(CASES):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
