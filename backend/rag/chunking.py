"""Heading-aware recursive chunking for the RAG ingestion pipeline.

The module consumes the standardized documents produced by ``data_load.py``,
wraps them as LangChain ``Document`` objects, splits them into heading-aware
sections, and then applies LangChain's ``RecursiveCharacterTextSplitter`` to
each section.

Chunk and document metadata follow the policy properties described in
``context/schema.md``. Chunks are serialized to a JSON file by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence, TypedDict, Union

from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # Support both package imports and direct script execution.
    from .data_load import Document as LoadedDocument
except ImportError:  # pragma: no cover - exercised when running as a script
    from data_load import Document as LoadedDocument

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

DEFAULT_CHUNK_SIZE_TOKENS = 500
DEFAULT_CHUNK_OVERLAP_TOKENS = 75
DEFAULT_TOKEN_ENCODING = "cl100k_base"
# Backwards-compatible names; units are tokens, not characters.
DEFAULT_CHUNK_SIZE = DEFAULT_CHUNK_SIZE_TOKENS
DEFAULT_CHUNK_OVERLAP = DEFAULT_CHUNK_OVERLAP_TOKENS
DEFAULT_OUTPUT_PATH = Path(__file__).with_name("chunks.json")

VALID_ROLES = ("Employee", "HR", "IT", "Admin")
VALID_STATUSES = frozenset({"active", "superseded", "draft"})

# Never change this: it keeps chunk IDs stable across ingestion runs.
CHUNK_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "phr/chunks")

# General HR/IT policies, readable by every role (schema.md permission matrix).
# Any other document without 'allowed_roles' is restricted to Admin.
GENERAL_POLICY_IDS = frozenset(
    [f"HR-{n:03d}" for n in range(1, 8)] + [f"IT-{n:03d}" for n in range(1, 4)]
)
DEPARTMENT_CODES = {"Human Resources": "HR", "Information Technology": "IT"}

_FRONT_MATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)
_HEADING_RE = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FIRST_H1_RE = re.compile(r"^[ \t]{0,3}#[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


class ChunkingError(RuntimeError):
    """Raised when a loaded document cannot be converted into valid chunks."""


class ChunkMetadata(TypedDict):
    """Metadata applied to every generated chunk."""

    chunk_id: str
    document_id: str
    document_title: str
    department: str
    category: str
    section: str
    section_path: str
    source_file: str
    version: str
    effective_date: str
    last_reviewed: str
    status: str
    chunk_index: int
    content_hash: str
    allowed_roles: list[str]
    text: str


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_front_matter(content: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML front matter from the document body."""
    text = content.lstrip("\ufeff")
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text

    yaml_text = match.group(1)
    body = text[match.end() :]
    if not yaml_text.strip():
        return {}, body

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - PyYAML ships with langchain-core
        raise ChunkingError(
            "The optional 'PyYAML' package is required to parse front matter."
        ) from exc

    try:
        parsed = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise ChunkingError(f"Invalid YAML front matter: {exc}") from exc

    if parsed is None:
        return {}, body
    if not isinstance(parsed, dict):
        raise ChunkingError("YAML front matter must be a mapping.")

    return {str(key).strip(): value for key, value in parsed.items()}, body


def _normalize_date(value: Any, *, field_name: str, fallback: str) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return fallback
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        candidate = value.strip()
        try:
            # Policy PDFs write dates as "1 January 2026".
            if candidate[-4:].isdigit() and " " in candidate:
                return datetime.strptime(candidate, "%d %B %Y").date().isoformat()
            return date.fromisoformat(candidate).isoformat()
        except ValueError as exc:
            raise ChunkingError(
                f"Metadata field '{field_name}' must be an ISO date (YYYY-MM-DD), "
                f"got {value!r}."
            ) from exc
    raise ChunkingError(
        f"Metadata field '{field_name}' must be an ISO date (YYYY-MM-DD), "
        f"got {value!r}."
    )


def _normalize_roles(value: Any) -> list[str]:
    if value is None:
        return ["Admin"]
    if isinstance(value, str):
        raw_roles = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        raw_roles = [str(part).strip() for part in value if str(part).strip()]
    else:
        raise ChunkingError(
            "Metadata field 'allowed_roles' must be a list or comma-separated string."
        )

    if not raw_roles:
        raise ChunkingError("Metadata field 'allowed_roles' must not be empty.")

    canonical = {role.lower(): role for role in VALID_ROLES}
    normalized: list[str] = []
    for raw_role in raw_roles:
        role = canonical.get(raw_role.lower())
        if role is None:
            raise ChunkingError(
                f"Unknown role {raw_role!r} in 'allowed_roles'. "
                f"Allowed roles: {', '.join(VALID_ROLES)}."
            )
        if role not in normalized:
            normalized.append(role)

    # Return roles in the canonical order used by the schema examples.
    return [role for role in VALID_ROLES if role in normalized]


def _fallback_date(metadata: dict[str, Any]) -> str:
    source = metadata.get("source")
    if source:
        try:
            path = Path(str(source))
            if path.exists():
                return datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()
        except OSError:
            pass
    return date.today().isoformat()


def _relative_source(
    metadata: dict[str, Any],
    base_dir: Path | None,
) -> str:
    source = metadata.get("source")
    if not source:
        return str(metadata.get("file_name") or "unknown")

    source_path = Path(str(source))
    try:
        resolved_source = source_path.resolve()
        if base_dir is not None:
            return resolved_source.relative_to(base_dir.resolve()).as_posix()
        return source_path.name
    except (OSError, ValueError):
        return source_path.name


def _infer_department(metadata: dict[str, Any]) -> str:
    source = metadata.get("source")
    if source:
        parts = {part.lower() for part in Path(str(source)).parts[:-1]}
        if "hr" in parts:
            return "HR"
        if "it" in parts:
            return "IT"
    return "General"


def _infer_title(body: str, metadata: dict[str, Any]) -> str:
    match = _FIRST_H1_RE.search(body)
    if match:
        title = match.group(1).strip()
        if title:
            return title
    metadata_title = metadata.get("title")
    if isinstance(metadata_title, str) and metadata_title.strip():
        return metadata_title.strip()
    file_name = metadata.get("file_name") or metadata.get("source")
    if file_name:
        return Path(str(file_name)).stem.replace("_", " ").replace("-", " ").title()
    return "Untitled"


def _resolve_metadata(
    front_matter: dict[str, Any],
    body: str,
    loaded_metadata: dict[str, Any],
    source_file: str,
) -> dict[str, Any]:
    fallback_date = _fallback_date(loaded_metadata)

    document_id = (
        front_matter.get("document_id")
        or front_matter.get("id")
        or Path(source_file).stem
    )
    document_id = str(document_id).strip()
    if not document_id:
        raise ChunkingError("Metadata field 'document_id' must not be empty.")

    document_title = (
        front_matter.get("title")
        or front_matter.get("document_title")
        or _infer_title(body, loaded_metadata)
    )
    document_title = str(document_title).strip()
    if not document_title:
        raise ChunkingError("Metadata field 'title' must not be empty.")

    department = front_matter.get("department")
    department = (
        str(department).strip() if department is not None else _infer_department(loaded_metadata)
    )
    if not department:
        department = "General"

    category = front_matter.get("category")
    category = str(category).strip() if category is not None else "General"
    if not category:
        category = "General"

    version = front_matter.get("version", "1.0")
    version = str(version).strip()
    if not version:
        raise ChunkingError("Metadata field 'version' must not be empty.")

    status = str(front_matter.get("status", "active")).strip().lower()
    if status not in VALID_STATUSES:
        raise ChunkingError(
            f"Invalid document status {status!r}. Allowed: {', '.join(sorted(VALID_STATUSES))}."
        )

    allowed_roles = front_matter.get("allowed_roles")
    if allowed_roles is None:
        if document_id in GENERAL_POLICY_IDS:
            allowed_roles = list(VALID_ROLES)
        else:
            logger.warning("%s has no allowed_roles; restricting to Admin.", source_file)
    for field in ("effective_date", "last_reviewed"):
        if not front_matter.get(field):
            logger.warning("%s has no %s; using the file date.", source_file, field)

    return {
        "document_id": document_id,
        "document_title": document_title,
        "department": department,
        "category": category,
        "source_file": source_file,
        "version": version,
        "effective_date": _normalize_date(
            front_matter.get("effective_date"),
            field_name="effective_date",
            fallback=fallback_date,
        ),
        "last_reviewed": _normalize_date(
            front_matter.get("last_reviewed"),
            field_name="last_reviewed",
            fallback=fallback_date,
        ),
        "status": status,
        "allowed_roles": _normalize_roles(allowed_roles),
    }


def _split_markdown_sections(text: str) -> list[tuple[list[str], str]]:
    """Split markdown-ish text into ``(heading_stack, body)`` sections.

    Lines inside fenced code blocks are treated as content, not headings.
    """
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    body_lines: list[str] = []
    fence_char: str | None = None
    fence_length = 0

    def flush() -> None:
        body = "\n".join(body_lines).strip()
        if body:
            sections.append(([title for _, title in stack], body))
        body_lines.clear()

    for line in text.splitlines():
        stripped = line.lstrip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)
            if fence_char is None:
                fence_char = marker[0]
                fence_length = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_length:
                fence_char = None
                fence_length = 0
            body_lines.append(line)
            continue

        if fence_char is None:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                if title:
                    stack.append((level, title))
                continue

        body_lines.append(line)

    flush()

    if not sections and text.strip():
        # Text without detected headings still needs a section to split.
        sections.append(([], text.strip()))

    return sections


def _section_metadata(
    document_title: str,
    heading_stack: Sequence[str],
) -> tuple[str, str]:
    if not heading_stack:
        return document_title, document_title

    parts = list(heading_stack)
    if parts[0].strip().lower() != document_title.strip().lower():
        parts.insert(0, document_title)

    section = heading_stack[-1]
    section_path = " > ".join(parts)
    return section, section_path


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc


def _resolve_chunk_setting(value: int | None, env_name: str, default: int) -> int:
    if value is None:
        return _env_int(env_name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{env_name} must be a positive integer.")
    return value


def _resolve_encoding(encoding_name: str | None) -> str:
    return (
        encoding_name
        or os.environ.get("CHUNK_TOKEN_ENCODING", "").strip()
        or DEFAULT_TOKEN_ENCODING
    )


def _build_splitter(
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str = DEFAULT_TOKEN_ENCODING,
) -> RecursiveCharacterTextSplitter:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    # Token-based splitting: size/overlap are measured in tokens using the
    # configured tiktoken encoding, not characters.
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=encoding_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )


def chunk_loaded_documents(
    documents: Iterable[LoadedDocument],
    *,
    base_dir: PathLike | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    encoding_name: str | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    """Chunk already-loaded documents and return document + chunk metadata.

    ``chunk_size`` and ``chunk_overlap`` are measured in tokens. When omitted,
    they default to ``CHUNK_SIZE_TOKENS`` / ``CHUNK_OVERLAP_TOKENS`` from the
    environment (falling back to 500 / 75 tokens).

    If ``errors`` is given, a bad document is recorded there and skipped.

    Returns a dictionary with two top-level keys:
      - ``documents``: document-level metadata (including content hash/counts)
      - ``chunks``: flat list of chunk records matching the schema metadata
    """
    resolved_chunk_size = _resolve_chunk_setting(
        chunk_size, "CHUNK_SIZE_TOKENS", DEFAULT_CHUNK_SIZE_TOKENS
    )
    resolved_chunk_overlap = _resolve_chunk_setting(
        chunk_overlap, "CHUNK_OVERLAP_TOKENS", DEFAULT_CHUNK_OVERLAP_TOKENS
    )
    splitter = _build_splitter(
        resolved_chunk_size,
        resolved_chunk_overlap,
        _resolve_encoding(encoding_name),
    )
    resolved_base = Path(base_dir).expanduser() if base_dir is not None else None

    document_records: list[dict[str, Any]] = []
    all_chunks: list[ChunkMetadata] = []
    seen: set[tuple[str, str]] = set()

    for loaded in documents:
        loaded_metadata = dict(loaded.get("metadata") or {})
        raw_content = loaded.get("content") or ""
        if not raw_content.strip():
            logger.warning(
                "Skipping empty document: %s",
                loaded_metadata.get("source", "<unknown>"),
            )
            continue

        try:
            front_matter, body = _parse_front_matter(raw_content)
            source_file = _relative_source(loaded_metadata, resolved_base)
            # PDF Field/Value table; YAML front matter takes precedence.
            table = {
                key.lower().replace(" ", "_"): value
                for key, value in loaded_metadata.pop("policy_fields", {}).items()
            }
            if "department" in table:
                table["department"] = DEPARTMENT_CODES.get(
                    table["department"], table["department"]
                )
            if "category" in table:  # "HR / Leave" -> "Leave"
                table["category"] = table["category"].split("/")[-1].strip()
            front_matter = {**table, **front_matter}
            doc_meta = _resolve_metadata(
                front_matter,
                body,
                loaded_metadata,
                source_file,
            )
            key = (doc_meta["document_id"], doc_meta["version"])
            if key in seen:
                raise ChunkingError(f"Duplicate document_id and version: {key}")
            seen.add(key)
        except ChunkingError as exc:
            source = loaded_metadata.get("source", "<unknown>")
            message = f"Failed to process metadata for '{source}': {exc}"
            if errors is None:
                raise ChunkingError(message) from exc
            logger.error("%s", message)
            errors.append(message)
            continue

        if not body.strip():
            logger.warning("Document has metadata but no body content: %s", source_file)
            body = ""

        # Wrap in a LangChain Document so the rest of the pipeline consumes
        # standard LangChain document objects.
        langchain_doc = LangChainDocument(
            page_content=body,
            metadata={**doc_meta, **loaded_metadata},
        )

        section_docs: list[LangChainDocument] = []
        for heading_stack, section_body in _split_markdown_sections(
            langchain_doc.page_content
        ):
            section, section_path = _section_metadata(
                doc_meta["document_title"], heading_stack
            )
            section_docs.append(
                LangChainDocument(
                    page_content=section_body,
                    metadata={
                        **langchain_doc.metadata,
                        "section": section,
                        "section_path": section_path,
                    },
                )
            )

        split_docs = splitter.split_documents(section_docs) if section_docs else []

        document_chunks: list[ChunkMetadata] = []
        chunk_index = 0
        for split_doc in split_docs:
            text = split_doc.page_content.strip()
            if not text:
                continue

            chunk_id = str(
                uuid.uuid5(
                    CHUNK_ID_NAMESPACE,
                    f"{doc_meta['document_id']}:{doc_meta['version']}:{chunk_index}",
                )
            )
            chunk: ChunkMetadata = {
                "chunk_id": chunk_id,
                "document_id": doc_meta["document_id"],
                "document_title": doc_meta["document_title"],
                "department": doc_meta["department"],
                "category": doc_meta["category"],
                "section": split_doc.metadata.get("section", doc_meta["document_title"]),
                "section_path": split_doc.metadata.get(
                    "section_path", doc_meta["document_title"]
                ),
                "source_file": doc_meta["source_file"],
                "version": doc_meta["version"],
                "effective_date": doc_meta["effective_date"],
                "last_reviewed": doc_meta["last_reviewed"],
                "status": doc_meta["status"],
                "chunk_index": chunk_index,
                "content_hash": _sha256(text),
                "allowed_roles": list(doc_meta["allowed_roles"]),
                "text": text,
            }
            document_chunks.append(chunk)
            chunk_index += 1

        document_record = {
            **doc_meta,
            "content_hash": _sha256(langchain_doc.page_content),
            "chunk_count": len(document_chunks),
            "chunk_ids": [chunk["chunk_id"] for chunk in document_chunks],
        }
        document_records.append(document_record)
        all_chunks.extend(document_chunks)

        logger.info(
            "Chunked %s into %d chunks (%d sections, chunk_size=%d tokens, "
            "overlap=%d tokens).",
            doc_meta["source_file"],
            len(document_chunks),
            len(section_docs),
            resolved_chunk_size,
            resolved_chunk_overlap,
        )

    return {"documents": document_records, "chunks": all_chunks}


def chunk_documents(
    documents: Iterable[LoadedDocument],
    *,
    base_dir: PathLike | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    encoding_name: str | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    """Chunk already-loaded documents and return document + chunk metadata.

    Sizes are measured in tokens. This is the pipeline boundary: pass the
    output of ``data_load.load_documents(...)`` here. ``base_dir`` controls
    how ``source_file`` paths are made relative; when omitted, the common
    parent directory of the loaded documents is used.
    """
    loaded_documents = list(documents)

    if base_dir is None:
        parents = []
        for loaded in loaded_documents:
            metadata = loaded.get("metadata") or {}
            source = metadata.get("source")
            if source:
                try:
                    parents.append(str(Path(str(source)).expanduser().resolve().parent))
                except OSError:
                    continue
        if parents:
            try:
                base_dir = Path(os.path.commonpath(parents))
            except ValueError:
                base_dir = None

    return chunk_loaded_documents(
        loaded_documents,
        base_dir=base_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        encoding_name=encoding_name,
        errors=errors,
    )


def save_chunks(
    result: dict[str, Any],
    output_path: PathLike = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Persist chunking output (documents + chunks) as UTF-8 JSON."""
    if "chunks" not in result or "documents" not in result:
        result = {"documents": [], "chunks": list(result)}

    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "documents": result.get("documents", []),
        "chunks": result.get("chunks", []),
    }
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Saved %d chunks from %d documents to %s",
        len(payload["chunks"]),
        len(payload["documents"]),
        destination,
    )
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chunk documents for the pHR RAG pipeline and save JSON output."
    )
    parser.add_argument("source", help="File or directory to load and chunk.")
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Output JSON file (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Base directory used to compute relative source_file paths.",
    )
    parser.add_argument(
        "--chunk-size",
        "--chunk-size-tokens",
        dest="chunk_size",
        type=int,
        default=None,
        help=(
            "Maximum chunk size in tokens "
            f"(default: CHUNK_SIZE_TOKENS or {DEFAULT_CHUNK_SIZE_TOKENS})."
        ),
    )
    parser.add_argument(
        "--chunk-overlap",
        "--chunk-overlap-tokens",
        dest="chunk_overlap",
        type=int,
        default=None,
        help=(
            "Chunk overlap in tokens "
            f"(default: CHUNK_OVERLAP_TOKENS or {DEFAULT_CHUNK_OVERLAP_TOKENS})."
        ),
    )
    parser.add_argument(
        "--token-encoding",
        default=None,
        help=f"tiktoken encoding (default: CHUNK_TOKEN_ENCODING or {DEFAULT_TOKEN_ENCODING}).",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not descend into nested directories.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        try:
            from .data_load import load_documents
        except ImportError:  # pragma: no cover - direct script execution
            from data_load import load_documents

        source_path = Path(args.source).expanduser()
        base_dir = args.base_dir
        if base_dir is None:
            base_dir = str(source_path if source_path.is_dir() else source_path.parent)

        errors: list[str] = []
        documents = load_documents(
            source_path,
            recursive=not args.no_recursive,
            errors=errors,
        )
        result = chunk_documents(
            documents,
            base_dir=base_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            encoding_name=args.token_encoding,
            errors=errors,
        )
        save_chunks(result, args.output)
        if errors:
            logger.error("%d file(s) were skipped; see errors above.", len(errors))
            return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary should report cleanly
        logger.error("Chunking failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "ChunkMetadata",
    "ChunkingError",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_SIZE_TOKENS",
    "DEFAULT_OUTPUT_PATH",
    "DEFAULT_TOKEN_ENCODING",
    "chunk_documents",
    "chunk_loaded_documents",
    "save_chunks",
]
