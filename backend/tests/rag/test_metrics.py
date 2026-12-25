"""Precision@k and Recall@k for dense, BM25 and hybrid retrieval.

Also evaluates unanswerable queries and logs the best dense cosine similarity
per query so the evidence gate can be calibrated between answerable and
unanswerable ranges.

Dense, BM25 and hybrid (alpha 0.5 / 0.7) use the same access filter and one
query embedding per query. Hybrid is scored ungated so it can be compared
directly with dense and BM25; the per-query gate is evaluated separately.

Run from the project root:
    python backend/tests/rag/test_metrics.py        # k=5
    python backend/tests/rag/test_metrics.py 3
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from weaviate.classes.query import HybridFusion, MetadataQuery  # noqa: E402

from rag.bm25 import bm25_search  # noqa: E402
from rag.embedding import (  # noqa: E402
    _resolve_collection_name,
    connect_weaviate,
    embed_query,
    initialize_embeddings,
)
from rag.retrieval import (  # noqa: E402
    GATE_CANDIDATES,
    _RETURN_PROPERTIES,
    _build_access_filter,
    _dense_similarity,
    _resolve_min_similarity,
)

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

# Topics absent from the policy corpus; retrieval should reject these.
UNANSWERABLE_CASES = (
    ("What is the pet insurance policy?", "Employee"),
    ("Does the company provide on-site childcare or a creche?", "Employee"),
    ("What is the employee stock option and equity vesting schedule?", "Employee"),
    ("How many months of sabbatical leave can I take after five years?", "Employee"),
    ("What is the gym membership reimbursement limit?", "Employee"),
    ("How do I apply for a company car lease?", "Employee"),
    ("Does the company pay for graduate tuition reimbursement?", "Employee"),
    ("Is there a parking allowance for employees who drive to work?", "Employee"),
    ("What is the policy for international business travel visas?", "Employee"),
    ("What is the mobile phone reimbursement limit?", "Employee"),
)

# Held-out paraphrases: never use these to choose the gate.
HOLDOUT_ANSWERABLE = (
    ("Will unused annual leave roll over to next year?", "Employee"),
    ("On what date do we get paid?", "Employee"),
    ("When am I due for a new work computer?", "Employee"),
    ("How fast will IT react to a critical outage?", "Employee"),
)
HOLDOUT_UNANSWERABLE = (
    ("Is there a canteen lunch subsidy?", "Employee"),
    ("Can I bring my dog to the office?", "Employee"),
    ("Do we get a bonus for referring a friend?", "Employee"),
    ("Is there a loan facility for buying a house?", "Employee"),
)

ALPHAS = (0.5, 0.7)


def score(files: list[str], relevant: set[str], k: int) -> tuple[float, float]:
    top = files[:k]
    precision = sum(f in relevant for f in top) / k
    recall = len(relevant & set(top)) / len(relevant)
    return precision, recall


def _with_retry(action: Callable[[], Any], *, attempts: int = 3, delay: float = 2.0) -> Any:
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as exc:  # noqa: BLE001 - retry transient cloud/network errors
            last = exc
            print(f"  (retry {attempt}/{attempts} after {type(exc).__name__})")
            if attempt < attempts:
                time.sleep(delay * attempt)
    assert last is not None
    raise last


def _hybrid_objects(
    collection: Any,
    query: str,
    query_vector: list[float],
    role: str,
    k: int,
    alpha: float,
) -> list[Any]:
    return collection.query.hybrid(
        query=query,
        vector=query_vector,
        limit=max(k, GATE_CANDIDATES),
        query_properties=list(("text", "section_path")),
        fusion_type=HybridFusion.RANKED,
        filters=_build_access_filter(role),
        return_properties=_RETURN_PROPERTIES,
        return_metadata=MetadataQuery(score=True, distance=True),
        include_vector=True,
        alpha=alpha,
    ).objects


def _best_cosine(objects: list[Any], query_vector: list[float]) -> float:
    return max(
        (
            similarity
            for obj in objects
            if (similarity := _dense_similarity(obj, query_vector)) is not None
        ),
        default=-1.0,
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    methods = ["dense", "bm25", *(f"hybrid_a{a}" for a in ALPHAS)]
    totals = {m: [0.0, 0.0] for m in methods}
    gate = _resolve_min_similarity(None)
    answerable_best: dict[float, list[float]] = {a: [] for a in ALPHAS}
    unanswerable_best: dict[float, list[float]] = {a: [] for a in ALPHAS}
    answerable_files: dict[float, list[list[str]]] = {a: [] for a in ALPHAS}

    embedder = initialize_embeddings()
    client = _with_retry(connect_weaviate)
    try:
        collection = client.collections.get(_resolve_collection_name())
        for query, role, relevant in CASES:
            query_vector = _with_retry(
                lambda: embed_query(query, embeddings=embedder)
            )
            access = _build_access_filter(role)
            dense = _with_retry(
                lambda: collection.query.near_vector(
                    near_vector=query_vector,
                    limit=k,
                    filters=access,
                    return_metadata=MetadataQuery(distance=True),
                ).objects
            )
            keyword = _with_retry(
                lambda: bm25_search(collection, query, k, filters=access).objects
            )
            results: dict[str, list[str]] = {
                "dense": [o.properties["source_file"] for o in dense],
                "bm25": [o.properties["source_file"] for o in keyword],
            }
            best_by_alpha: dict[float, float] = {}
            for alpha in ALPHAS:
                objects = _with_retry(
                    lambda alpha=alpha: _hybrid_objects(
                        collection, query, query_vector, role, k, alpha
                    )
                )
                files = [o.properties["source_file"] for o in objects[:k]]
                results[f"hybrid_a{alpha}"] = files
                answerable_files[alpha].append(files)
                best_by_alpha[alpha] = _best_cosine(objects, query_vector)
                answerable_best[alpha].append(best_by_alpha[alpha])

            print(f"\n{query}")
            print(
                "  best_cosine: "
                + "  ".join(f"alpha={a}: {best_by_alpha[a]:.4f}" for a in ALPHAS)
                + f"  gate={gate:.2f}"
            )
            for method in methods:
                precision, recall = score(results[method], relevant, k)
                totals[method][0] += precision
                totals[method][1] += recall
                print(f"  {method:<10} P@{k}={precision:.2f}  R@{k}={recall:.2f}")
                if method.startswith("hybrid") and recall < 1:
                    print(f"             missed: {sorted(relevant - set(results[method]))}")

        for query, role in UNANSWERABLE_CASES:
            query_vector = _with_retry(
                lambda: embed_query(query, embeddings=embedder)
            )
            best_by_alpha = {}
            for alpha in ALPHAS:
                objects = _with_retry(
                    lambda alpha=alpha: _hybrid_objects(
                        collection, query, query_vector, role, k, alpha
                    )
                )
                best_by_alpha[alpha] = _best_cosine(objects, query_vector)
                unanswerable_best[alpha].append(best_by_alpha[alpha])
            print(f"\n[unanswerable] {query}")
            print(
                "  best_cosine: "
                + "  ".join(f"alpha={a}: {best_by_alpha[a]:.4f}" for a in ALPHAS)
            )

        print(f"\nHeld-out check (alpha={ALPHAS[-1]}, gate={gate:.2f})")
        for cases, should_pass in (
            (HOLDOUT_ANSWERABLE, True),
            (HOLDOUT_UNANSWERABLE, False),
        ):
            for query, role in cases:
                query_vector = _with_retry(
                    lambda: embed_query(query, embeddings=embedder)
                )
                objects = _with_retry(
                    lambda: _hybrid_objects(
                        collection, query, query_vector, role, k, ALPHAS[-1]
                    )
                )
                best = _best_cosine(objects, query_vector)
                verdict = "ok" if (best >= gate) == should_pass else "WRONG"
                print(f"  {verdict:<5} {best:.4f}  {query}")
    finally:
        client.close()

    total_answerable = len(CASES)
    print(f"\nMEAN over {total_answerable} answerable queries")
    for method in methods:
        precision, recall = totals[method]
        print(
            f"  {method:<10} P@{k}={precision / total_answerable:.2f}  "
            f"R@{k}={recall / total_answerable:.2f}"
        )

    print("\nBest-cosine ranges")
    for alpha in ALPHAS:
        min_answerable = min(answerable_best[alpha])
        max_unanswerable = max(unanswerable_best[alpha])
        print(
            f"  alpha={alpha}: answerable min={min_answerable:.4f} "
            f"| unanswerable max={max_unanswerable:.4f}"
        )
        if max_unanswerable < min_answerable:
            midpoint = (max_unanswerable + min_answerable) / 2
            print(f"    separable -> suggested gate midpoint {midpoint:.4f}")
        else:
            print("    WARNING: answerable and unanswerable ranges overlap")

    sweep_alpha = ALPHAS[-1]
    print(f"\nPer-query gate sweep (hybrid alpha={sweep_alpha})")
    max_un = max(unanswerable_best[sweep_alpha])
    min_ans = min(answerable_best[sweep_alpha])
    gate_candidates = sorted(
        {
            0.0,
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            round(max_un, 4),
            round((max_un + min_ans) / 2, 4),
            round(min_ans, 4),
        }
    )
    for candidate in gate_candidates:
        if not 0.0 <= candidate <= 1.0:
            continue
        ps: list[float] = []
        rs: list[float] = []
        rejected = 0
        for (query, _, relevant), files, best in zip(
            CASES, answerable_files[sweep_alpha], answerable_best[sweep_alpha]
        ):
            gated = files if best >= candidate else []
            if not gated:
                rejected += 1
            precision, recall = score(gated, relevant, k)
            ps.append(precision)
            rs.append(recall)
        accepted_unanswerable = sum(
            1 for best in unanswerable_best[sweep_alpha] if best >= candidate
        )
        print(
            f"  gate={candidate:.4f}: P@{k}={sum(ps) / len(ps):.2f} "
            f"R@{k}={sum(rs) / len(rs):.2f} "
            f"answerable_empty={rejected} "
            f"unanswerable_accepted={accepted_unanswerable}"
        )

    print(
        f"\nCurrent default gate: {gate:.2f} | "
        f"Total evaluation queries: {total_answerable + len(UNANSWERABLE_CASES)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
