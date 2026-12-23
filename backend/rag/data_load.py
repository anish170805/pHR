"""Reusable document loader for the RAG ingestion pipeline.

This module is responsible only for loading documents from a file or directory
via LangChain document loaders and returning a consistent structure that any
downstream RAG component can consume.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, TypedDict, Union

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

TEXT_EXTENSIONS = frozenset(
    {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json"}
)
HTML_EXTENSIONS = frozenset({".html", ".htm"})
PDF_EXTENSIONS = frozenset({".pdf"})
DOCX_EXTENSIONS = frozenset({".docx"})

SUPPORTED_EXTENSIONS = (
    TEXT_EXTENSIONS | HTML_EXTENSIONS | PDF_EXTENSIONS | DOCX_EXTENSIONS
)


class Document(TypedDict):
    """Standardized representation of a loaded document."""

    content: str
    metadata: dict[str, Any]


class DataLoadError(RuntimeError):
    """Raised when a supported document cannot be read or parsed."""


def is_supported(file_path: PathLike) -> bool:
    """Return whether the given path has a supported file extension."""
    return Path(file_path).suffix.lower() in SUPPORTED_EXTENSIONS


def _structure_pdf(path: Path, pages: list[Any]) -> list[Any]:
    """Mark PDF headings, drop page labels and extract the Field/Value table.

    Bold text of 16pt+ becomes ``# title`` and 11.5pt+ becomes ``## heading``.
    """
    import pymupdf

    fields: dict[str, str] = {}
    with pymupdf.open(path) as pdf:
        for number, (page, item) in enumerate(zip(pdf, pages)):
            table_box = None
            if number == 0:
                for table in page.find_tables().tables:
                    rows = []
                    for row in table.extract():
                        cells = [
                            " ".join(cell.split())
                            for cell in (row or [])
                            if cell and cell.strip()
                        ]
                        if cells:
                            rows.append(cells)
                    if (
                        rows
                        and len(rows[0]) >= 2
                        and rows[0][0].lower() == "field"
                        and rows[0][1].lower() == "value"
                    ):
                        fields = {
                            row[0]: row[1]
                            for row in rows[1:]
                            if len(row) >= 2 and row[0]
                        }
                        table_box = pymupdf.Rect(table.bbox)
                        break

            lines: list[str] = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = line["spans"]
                    text = "".join(span["text"] for span in spans).strip()
                    if not text:
                        continue
                    box = pymupdf.Rect(line["bbox"])
                    if table_box and table_box.contains((box.tl + box.br) / 2):
                        continue
                    size = spans[0]["size"]
                    if size <= 8.5 and re.fullmatch(r"Page \d+", text):
                        continue
                    if "Bold" in spans[0]["font"] and size >= 16:
                        text = f"# {text}"
                    elif "Bold" in spans[0]["font"] and size >= 11.5:
                        text = f"## {text}"
                    lines.append(text)
            item.page_content = "\n".join(lines)

    if not any(item.page_content.strip() for item in pages):
        raise DataLoadError(
            f"No extractable text in '{path}' (scanned PDF? it needs OCR)."
        )
    if fields:
        pages[0].metadata["policy_fields"] = fields
    return pages


def _load_with_langchain_loader(path: Path, extension: str) -> list[Any]:
    """Load one file using the appropriate LangChain document loader."""
    try:
        if extension in PDF_EXTENSIONS:
            from langchain_community.document_loaders import PyMuPDFLoader

            return _structure_pdf(path, PyMuPDFLoader(str(path)).load())

        if extension in HTML_EXTENSIONS:
            from langchain_community.document_loaders import BSHTMLLoader

            return BSHTMLLoader(
                str(path),
                open_encoding="utf-8-sig",
                bs_kwargs={"features": "html.parser"},
            ).load()

        if extension in DOCX_EXTENSIONS:
            from langchain_community.document_loaders import Docx2txtLoader

            return Docx2txtLoader(str(path)).load()

        if extension in {".csv", ".tsv"}:
            from langchain_community.document_loaders import CSVLoader

            delimiter = "\t" if extension == ".tsv" else ","
            return CSVLoader(
                str(path),
                csv_args={"delimiter": delimiter},
            ).load()

        if extension in TEXT_EXTENSIONS:
            from langchain_community.document_loaders import TextLoader

            return TextLoader(
                str(path),
                encoding="utf-8",
                autodetect_encoding=True,
            ).load()

    except ImportError as exc:
        raise DataLoadError(
            f"Missing dependency for loading '{extension}' files: {exc}"
        ) from exc

    raise DataLoadError(f"Unsupported file format '{extension or '<none>'}' for file: {path}")


def _combine_loaded_documents(
    loaded: list[Any],
    path: Path,
    extension: str,
) -> Document:
    """Normalize one or more LangChain Documents into the RAG Document shape."""
    content_parts = [
        item.page_content.strip()
        for item in loaded
        if getattr(item, "page_content", None) and item.page_content.strip()
    ]
    content = "\n\n".join(content_parts)

    metadata: dict[str, Any] = {}
    if loaded:
        first_metadata = getattr(loaded[0], "metadata", None) or {}
        for key, value in first_metadata.items():
            # "page" would wrongly describe the merged document as page 0.
            if key in ("source", "page") or value in (None, ""):
                continue
            metadata[key] = value

    metadata.update(
        {
            "source": str(path.resolve()),
            "file_name": path.name,
            "extension": extension,
            "size_bytes": path.stat().st_size,
        }
    )

    return {"content": content, "metadata": metadata}


def load_document(file_path: PathLike) -> Document:
    """Load a single supported file into a standardized document.

    File extensions are routed to LangChain document loaders (e.g.
    ``PyMuPDFLoader`` for PDFs, ``TextLoader`` for text/markdown, etc.).
    The returned dictionary contains ``content`` and ``metadata`` and can be
    passed to any downstream RAG component.
    """
    path = Path(file_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{extension or '<none>'}' for file: {path}"
        )

    try:
        loaded = _load_with_langchain_loader(path, extension)
        return _combine_loaded_documents(loaded, path, extension)
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError(f"Failed to load file '{path}': {exc}") from exc


def load_documents(
    source: PathLike,
    recursive: bool = True,
    errors: list[str] | None = None,
) -> list[Document]:
    """Load documents from a file or directory.

    Args:
        source: Path to a supported file or a directory containing files.
        recursive: When ``source`` is a directory, also load supported files
            from nested subdirectories.
        errors: If given, a directory file that fails to load is recorded here
            and skipped instead of stopping the run.

    Returns:
        A list of standardized documents, each with ``content`` and
        ``metadata`` keys. For directories, files are processed in a
        deterministic sorted order, and unsupported file formats are skipped.

    Raises:
        FileNotFoundError: If ``source`` does not exist.
        ValueError: If ``source`` is empty or is an unsupported single file.
        DataLoadError: If a supported file cannot be read or parsed.
    """
    if source is None or (isinstance(source, str) and not source.strip()):
        raise ValueError("Source path must not be empty.")

    path = Path(source).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"Source path not found: {path}")

    if path.is_file():
        return [load_document(path)]

    if not path.is_dir():
        raise ValueError(f"Source must be a file or directory: {path}")

    candidates = path.rglob("*") if recursive else path.glob("*")
    files = sorted(
        (candidate for candidate in candidates if candidate.is_file()),
        key=lambda item: str(item).lower(),
    )

    documents: list[Document] = []
    for file_path in files:
        if not is_supported(file_path):
            logger.debug("Skipping unsupported file: %s", file_path)
            continue
        try:
            documents.append(load_document(file_path))
        except DataLoadError as exc:
            if errors is None:
                raise
            logger.error("%s", exc)
            errors.append(str(exc))

    return documents


__all__ = [
    "DataLoadError",
    "Document",
    "SUPPORTED_EXTENSIONS",
    "is_supported",
    "load_document",
    "load_documents",
]
