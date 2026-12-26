"""Read-only comparison of an old and a migrated policy collection.

Usage (from the project root):
    python backend/utils/verify_collection.py phr_policies phr_policies_v2
"""

import sys
from collections import Counter
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rag.embedding import connect_weaviate  # noqa: E402


def _chunks(collection) -> dict:
    chunks = {}
    for item in collection.iterator():
        properties = dict(item.properties)
        properties["allowed_roles"] = sorted(properties.get("allowed_roles") or [])
        chunks[properties["chunk_id"]] = properties
    return chunks


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    old_name, new_name = sys.argv[1:]
    client = connect_weaviate()
    try:
        old = _chunks(client.collections.get(old_name))
        new_collection = client.collections.get(new_name)
        new = _chunks(new_collection)
        tokenization = next(
            p.tokenization
            for p in new_collection.config.get().properties
            if p.name == "allowed_roles"
        )
    finally:
        client.close()

    per_old = Counter(c["document_id"] for c in old.values())
    per_new = Counter(c["document_id"] for c in new.values())
    print(f"chunks: {len(old)} -> {len(new)}")
    print(f"documents: {len(per_old)} -> {len(per_new)}")
    print(f"allowed_roles tokenization: {tokenization.value}")
    for document_id in sorted(set(per_old) | set(per_new)):
        print(f"  {document_id}: {per_old[document_id]} -> {per_new[document_id]}")

    missing = sorted(set(old) - set(new))
    added = sorted(set(new) - set(old))
    changed = []
    for chunk_id in sorted(set(old) & set(new)):
        keys = [k for k in old[chunk_id] if old[chunk_id][k] != new[chunk_id].get(k)]
        if keys:
            changed.append(f"{chunk_id}: {', '.join(keys)}")
    for label, items in (("missing", missing), ("added", added), ("changed", changed)):
        print(f"{label}: {len(items)}")
        for item in items[:20]:
            print(f"  {item}")

    ok = not (missing or added or changed) and bool(new) and tokenization.value == "field"
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
