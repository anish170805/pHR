"""Delete the Weaviate collection; the ingestion pipeline recreates it.

Usage (from the project root or ``backend``):
    python backend/utils/recreate_collection.py
    python utils/recreate_collection.py
    python backend/rag/pipeline.py
"""

import sys
from pathlib import Path

# When this file is run by path, Python adds ``backend/utils`` to sys.path,
# rather than the ``backend`` directory that contains the ``rag`` package.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rag.embedding import _resolve_collection_name, connect_weaviate


def main() -> None:
    name = _resolve_collection_name()
    client = connect_weaviate()
    try:
        if client.collections.exists(name):
            client.collections.delete(name)
            print(f"Deleted '{name}'.")
        else:
            print(f"'{name}' does not exist.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
