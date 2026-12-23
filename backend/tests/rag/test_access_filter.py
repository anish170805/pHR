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


def main() -> int:
    failures = 0
    for query, document_id, allowed in CASES:
        print(f"\n{document_id}: {query}")
        for role in ROLES:
            found = {d.metadata.get("document_id") for d in retrieve_documents(query, 5, role=role)}
            expected = role in allowed
            ok = (document_id in found) == expected
            failures += not ok
            print(f"  {'PASS' if ok else 'FAIL'} {role:<8} expected={expected!s:<5} got={sorted(found)}")
    print(f"\n{failures} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
