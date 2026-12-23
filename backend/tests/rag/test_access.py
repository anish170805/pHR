"""Access-control verification for the retrieval layer.

Verifies that:
1. The ``role`` keyword is required (raises ``TypeError`` if omitted)
2. The Weaviate pre-filter ``status=active AND allowed_roles contains_any [role]``
   is applied, so restricted chunks are excluded for unauthorized roles.
3. HR can see restricted content that Employee cannot.

Run with:
    python -m pytest backend/tests/rag/test_access.py -v
or directly:
    python backend/tests/rag/test_access.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make `rag` importable from anywhere in the project
_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from rag.retrieval import retrieve_documents, RetrievalAuthorizationError  # noqa: E402


def _role_allowed(metadata: dict, role: str) -> bool:
    """Check if a document's metadata permits the given role."""
    status = str(metadata.get("status", "")).strip().lower()
    allowed = metadata.get("allowed_roles", [])
    return status == "active" and role in allowed


def test_role_required():
    """Omitting the required ``role`` keyword must raise ``TypeError``."""
    try:
        retrieve_documents("test query", k=3)  # type: ignore
        print("FAIL: Missing role did not raise error", file=sys.stderr)
        return False
    except TypeError as e:
        print(f"PASS: Missing role raised TypeError: {e}")
        return True
    except Exception as e:
        print(f"FAIL: Wrong exception type: {type(e).__name__}: {e}", file=sys.stderr)
        return False


def test_employee_filters_out_hr_restricted():
    """Employee querying must NOT return chunks whose ``allowed_roles`` excludes ``Employee``.

    The Weaviate pre-filter ``status=active AND allowed_roles contains_any [role]``
    should strip out HR-/Admin-only chunks before similarity ranking.
    """
    try:
        docs = retrieve_documents(
            "salary bands compensation",
            k=5,
            role="Employee",
        )
        # Check every returned document: if it's active and its allowed_roles
        # does NOT include Employee, that's a filter failure.
        for d in docs:
            m = d.metadata
            if m.get("status", "").strip().lower() == "active" and "Employee" not in m.get("allowed_roles", []):
                print(
                    f"FAIL: Employee retrieved non-authorized chunk: "
                    f"{m.get('source_file')}, allowed_roles={m.get('allowed_roles')}",
                    file=sys.stderr,
                )
                return False
        print(
            f"PASS: Employee got {len(docs)} result(s); all authorized for Employee"
        )
        return True
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return False


def test_hr_see_restricted_content():
    """HR querying should return chunks that Employee cannot see.

    Restricted chunks have ``allowed_roles: [\"HR\", \"Admin\"]``.
    HR should be able to retrieve them; Employee should not.
    """
    try:
        hr_docs = retrieve_documents(
            "salary bands compensation",
            k=5,
            role="HR",
        )
        emp_docs = retrieve_documents(
            "salary bands compensation",
            k=5,
            role="Employee",
        )
        # HR should get at least as many docs as Employee
        if len(hr_docs) < len(emp_docs):
            print(
                f"FAIL: HR got {len(hr_docs)} results while Employee got {len(emp_docs)}; "
                "HR should see more (or equal) due to broader role eligibility",
                file=sys.stderr,
            )
            return False
        # Verify at least one HR result has allowed_roles containing HR but not Employee
        hr_has_restricted = any(
            m.get("status", "").strip().lower() == "active"
            and "HR" in m.get("allowed_roles", [])
            and "Employee" not in m.get("allowed_roles", [])
            for m in (d.metadata for d in hr_docs)
        )
        if not hr_has_restricted:
            print(
                "FAIL: HR results have no restricted chunks (allowed_roles HR-only)",
                file=sys.stderr,
            )
            return False
        print(
            f"PASS: HR got {len(hr_docs)} results, Employee got {len(emp_docs)}; "
            "HR can see restricted chunks (allowed_roles HR/Admin only)"
        )
        return True
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    results = [
        test_role_required(),
        test_employee_filters_out_hr_restricted(),
        test_hr_see_restricted_content(),
    ]
    passed = sum(1 for r in results if r)
    failed = sum(1 for r in results if not r)
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
