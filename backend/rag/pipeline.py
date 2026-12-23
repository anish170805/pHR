"""Ingestion pipeline: load -> chunk -> embed -> store in Weaviate Cloud.

Retrieval is deliberately separate; see ``retrieval.py``.

Usage (from the project root):
    python backend/rag/pipeline.py              # ingest DATA_DIR from .env
    python backend/rag/pipeline.py --dry-run    # load and chunk only
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:  # Support both package imports and direct script execution.
    from .chunking import chunk_documents
    from .data_load import load_documents
    from .embedding import store_embeddings
except ImportError:  # pragma: no cover - exercised when running as a script
    from chunking import chunk_documents  # type: ignore[no-redef]
    from data_load import load_documents  # type: ignore[no-redef]
    from embedding import store_embeddings  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PipelineConfigError(RuntimeError):
    """Raised when required pipeline configuration is missing or invalid."""


def _resolve_data_dir() -> Path:
    """Resolve the policy data directory from the DATA_DIR environment variable."""
    raw = os.environ.get("DATA_DIR", "").strip()
    if not raw:
        raise PipelineConfigError(
            "Missing required environment variable 'DATA_DIR'. "
            "Set the policy corpus directory in the project .env file."
        )

    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def run_ingestion(
    source: str | Path | None = None,
    *,
    collection_name: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest a file or directory and return a summary.

    When ``source`` is omitted, the ``DATA_DIR`` value from ``.env`` is used.
    Files that fail to load or chunk are skipped and listed in ``errors``.
    With ``dry_run`` nothing is embedded or stored.
    """
    path = _resolve_data_dir() if source is None else Path(source).expanduser()
    errors: list[str] = []

    documents = load_documents(path, errors=errors)
    result = chunk_documents(
        documents,
        base_dir=path if path.is_dir() else path.parent,
        errors=errors,
    )
    chunks = result["chunks"]
    logger.info(
        "Prepared %d chunk(s) from %d document(s).",
        len(chunks),
        len(result["documents"]),
    )
    if not chunks:
        errors.append(f"No chunks were produced from '{path}'.")

    stored = 0
    if chunks and not dry_run:
        stored = store_embeddings(chunks, collection_name=collection_name)[
            "stored_count"
        ]

    return {
        "documents": len(result["documents"]),
        "chunks": len(chunks),
        "stored": stored,
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the RAG ingestion pipeline.")
    parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="File or directory to ingest (default: DATA_DIR from .env).",
    )
    parser.add_argument("--collection", help="Override WEAVIATE_COLLECTION.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Load and chunk without storing."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        summary = run_ingestion(
            args.source, collection_name=args.collection, dry_run=args.dry_run
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports cleanly
        logger.error("Ingestion failed: %s", exc)
        return 1

    logger.info(
        "Done: %d document(s), %d chunk(s), %d stored, %d error(s).",
        summary["documents"],
        summary["chunks"],
        summary["stored"],
        len(summary["errors"]),
    )
    for error in summary["errors"]:
        logger.error("%s", error)
    return 1 if summary["errors"] else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
