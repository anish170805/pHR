"""Delete the Weaviate collection; the ingestion pipeline recreates it.

Usage (from the project root):
    python backend/recreate_collection.py
    python backend/rag/pipeline.py
"""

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
