"""Integration check for semantic retrieval against Weaviate.

Runs the prompt defined in ``PROMPT`` through ``rag.retrieval.retrieve_documents``
and prints/asserts the policy chunks retrieved from the configured Weaviate
collection (the vectors written by the ingestion pipeline).

Run directly (uses the project-root .env):

    python backend/tests/rag/test_retrieval.py

Two retrieval tests are defined, one per role (``Employee`` and ``HR``).

Optional overrides:

    python backend/tests/rag/test_retrieval.py --query "leave policy" --k 5
    python backend/tests/rag/test_retrieval.py --role HR
    python backend/tests/rag/test_retrieval.py --collection phr_policies

The test functions are also pytest-compatible (no pytest import required).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from any working directory: make ``backend`` importable so
# ``rag`` resolves as a namespace package.
BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rag.retrieval import DEFAULT_TOP_K, retrieve_documents  # noqa: E402

# Prompt to test retrieval with. Edit this to try other questions.
PROMPT = "What is the work from home policy?"

# Number of chunks to retrieve.
TOP_K = 3

# Roles tested for access filtering (Employee / HR / IT / Admin).
EMPLOYEE_ROLE = "Employee"
HR_ROLE = "HR"

# Collection override; None uses WEAVIATE_COLLECTION / ``phr_policies``.
COLLECTION_NAME: str | None = None


def _print_results(query: str, documents: list) -> None:
    print(f"Query: {query!r}")
    print(f"Retrieved {len(documents)} document(s):\n")
    for rank, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        title = metadata.get("document_title") or metadata.get("source_file")
        print(f"--- Result {rank} ---")
        print(f"source_file: {metadata.get('source_file')}")
        print(f"document_title: {title}")
        print(f"section: {metadata.get('section')}")
        print(f"department: {metadata.get('department')}")
        print(f"status: {metadata.get('status')}")
        print(f"allowed_roles: {metadata.get('allowed_roles')}")
        print(f"chunk_id: {metadata.get('chunk_id')}")
        if "distance" in metadata:
            print(f"distance: {metadata.get('distance')}")
            print(f"similarity_score: {metadata.get('similarity_score')}")
        print("content:")
        content = (document.page_content or "").strip()
        print(content[:1000] + ("..." if len(content) > 1000 else ""))
        print()


def _retrieve_for_role(role: str) -> list:
    """Retrieve policy chunks for PROMPT as ``role`` and validate the results."""
    documents = retrieve_documents(
        PROMPT,
        TOP_K,
        role=role,
        collection_name=COLLECTION_NAME,
    )

    assert documents, (
        f"No documents retrieved for {PROMPT!r} as role {role!r}. "
        "Check that policy chunks were ingested into Weaviate."
    )
    assert len(documents) <= TOP_K, (
        f"Expected at most {TOP_K} documents, got {len(documents)}."
    )
    for index, document in enumerate(documents):
        assert hasattr(document, "page_content"), (
            f"Result {index} is not a LangChain Document."
        )
        assert isinstance(document.page_content, str) and document.page_content.strip(), (
            f"Result {index} has empty content."
        )
        assert isinstance(document.metadata, dict), (
            f"Result {index} has missing metadata."
        )
        metadata = document.metadata
        assert metadata.get("status") == "active", (
            f"Result {index} is not active: {metadata.get('status')!r}"
        )
        allowed_roles = metadata.get("allowed_roles")
        assert isinstance(allowed_roles, (list, tuple)) and role in allowed_roles, (
            f"Result {index} is not permitted for role {role!r}: {allowed_roles!r}"
        )

    return documents


def test_retrieve_documents_employee() -> list:
    """Retrieve policy chunks for PROMPT as an Employee."""
    return _retrieve_for_role(EMPLOYEE_ROLE)


def test_retrieve_documents_hr() -> list:
    """Retrieve policy chunks for PROMPT as HR."""
    return _retrieve_for_role(HR_ROLE)


def main(argv: list[str] | None = None) -> int:
    global PROMPT, TOP_K, COLLECTION_NAME

    parser = argparse.ArgumentParser(
        description="Run retrieval tests against the Weaviate policy collection."
    )
    parser.add_argument(
        "--query",
        default=PROMPT,
        help="Query to retrieve with (default: PROMPT constant in this file).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=TOP_K,
        help=f"Number of documents to retrieve (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--role",
        default=None,
        help=(
            "Run only the test for this role (Employee or HR). "
            "Default: run both tests."
        ),
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help="Weaviate collection override (default: WEAVIATE_COLLECTION).",
    )
    args = parser.parse_args(argv)

    PROMPT = args.query
    TOP_K = args.k
    COLLECTION_NAME = args.collection

    tests = [
        (EMPLOYEE_ROLE, test_retrieve_documents_employee),
        (HR_ROLE, test_retrieve_documents_hr),
    ]
    if args.role is not None:
        selected = [item for item in tests if item[0].lower() == args.role.strip().lower()]
        if not selected:
            print(
                f"Unknown test role {args.role!r}; expected one of "
                f"{', '.join(role for role, _ in tests)}.",
                file=sys.stderr,
            )
            return 1
        tests = selected

    failed = False
    for role, test_fn in tests:
        try:
            documents = test_fn()
        except Exception as exc:  # noqa: BLE001 - CLI boundary reports cleanly
            print(
                f"Retrieval test for role {role!r} FAILED: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            failed = True
            continue
        print(f"=== Role: {role} ===")
        _print_results(PROMPT, documents)
        print(f"Retrieval test for role {role!r} PASSED.\n")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
