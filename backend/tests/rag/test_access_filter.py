"""Role access-filter check against the restricted test policies.

Run after ingestion:  python backend/tests/rag/test_access_filter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rag.retrieval import retrieve_documents  # noqa: E402

ROLES = ("Employee", "HR", "IT", "Admin")

# (query, restricted document_id, roles allowed to see it)
CASES = (
    ("What are the salary bands and annual increment percentages?", "HR-101", {"HR", "Admin"}),
    ("What are the disciplinary warning levels and investigation timeline?", "HR-102", {"HR", "Admin"}),
    ("How do break-glass accounts and privileged access work?", "IT-101", {"IT", "Admin"}),
    ("How is a lost laptop or phishing incident contained?", "IT-102", {"IT", "Admin"}),
    ("How is access revoked and assets recovered during offboarding?", "HR-103", {"HR", "IT", "Admin"}),
    ("What are the executive pay and restructuring severance rules?", "ADM-001", {"Admin"}),
)

# Open to everyone: each role must get evidence, including IT.
OPEN_QUERIES = (
    "What are the password requirements?",
    "How does the leave policy work?",
)


def _retrieve(query: str, role: str):
    """Return documents, or None if retrieval raised (e.g. the stopword error)."""
    try:
        return retrieve_documents(query, 5, role=role)
    except Exception as exc:  # noqa: BLE001 - report and keep checking roles
        print(f"  ERROR {role}: {exc}")
        return None


def main() -> int:
    failures = 0
    for query in OPEN_QUERIES:
        print(f"\nopen: {query}")
        for role in ROLES:
            documents = _retrieve(query, role)
            ok = bool(documents) and all(
                role in d.metadata.get("allowed_roles", []) for d in documents
            )
            failures += not ok
            print(f"  {'PASS' if ok else 'FAIL'} {role}")
    for query, document_id, allowed in CASES:
        print(f"\n{document_id}: {query}")
        for role in ROLES:
            documents = _retrieve(query, role)
            if documents is None:
                failures += 1
                continue
            found = {d.metadata.get("document_id") for d in documents}
            expected = role in allowed
            ok = (document_id in found) == expected
            failures += not ok
            print(f"  {'PASS' if ok else 'FAIL'} {role:<8} expected={expected!s:<5} got={sorted(found)}")
    print(f"\n{failures} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
