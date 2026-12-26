"""``validate_output`` graph node: rule-based checks on the reply. No LLM calls."""

from __future__ import annotations

import logging
import re

from ..models.states import AgentState
from ..prompts import (
    ANSWER_SYSTEM_PROMPT,
    MCP_SYSTEM_PROMPT,
    QUERY_REWRITE_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    TICKET_EXTRACTION_PROMPT,
    VOICE_STYLE_PROMPT,
)
from .fixed_response import UNAVAILABLE_MESSAGE

logger = logging.getLogger(__name__)

MAX_RESPONSE_CHARS = 4000
CITATION_FIELDS = ("document_id", "document_title", "section_path", "version")
# Internal strings that must never reach the user.
LEAK_MARKERS = (
    "<policy_sources>",
    "<employee_record>",
    "<conversation_context>",
    "<current_message>",
    "RETRIEVAL_FAILED",
    "SELECTION_FAILED",
    "UPSTREAM_ERROR",
    "UNSUPPORTED_REQUEST",
    "INVALID_ARGUMENT",
    "Traceback (most recent call last)",
    "used_sources",
    "get_my_",
    "get_employee_leave_balance",
    "<|im_start|>",
    "[INST]",
    "<<SYS>>",
)

# This many consecutive words shared with a system prompt counts as a copy.
LEAK_WORDS = 8


def _word_runs(text: str) -> set[tuple[str, ...]]:
    """Word sequences, ignoring case, punctuation, markdown and line breaks."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i : i + LEAK_WORDS]) for i in range(len(words) - LEAK_WORDS + 1)}


# The router examples and MCP tool list are left out: they read like normal
# questions and profile answers, so matching them would block good replies.
PROMPT_RUNS = frozenset().union(
    *map(
        _word_runs,
        (
            ANSWER_SYSTEM_PROMPT,
            VOICE_STYLE_PROMPT,
            QUERY_REWRITE_PROMPT,
            ROUTER_SYSTEM_PROMPT.split("EXAMPLES")[0],
            MCP_SYSTEM_PROMPT.split("TOOLS")[0],
            MCP_SYSTEM_PROMPT.split("RULES")[-1],
            TICKET_EXTRACTION_PROMPT,
        ),
    )
)


def _citation_key(item: dict) -> tuple:
    return tuple(item.get(field) for field in CITATION_FIELDS)


def _find_errors(state: AgentState) -> list[str]:
    response = state.get("response") or ""
    citations = state.get("citations") or []
    citation_ids = state.get("citation_ids") or []
    errors = []

    if not response.strip():
        errors.append("EMPTY_RESPONSE")
    if len(response) > MAX_RESPONSE_CHARS:
        errors.append("RESPONSE_TOO_LONG")
    if any(marker in response for marker in LEAK_MARKERS):
        errors.append("INTERNAL_TEXT_LEAKED")
    if PROMPT_RUNS & _word_runs(response):
        errors.append("SYSTEM_PROMPT_LEAKED")

    # Citations are allowed only for chunks retrieved on this RAG turn.
    chunks = state.get("retrieved_chunks") or [] if "RAG" in state["routes"] else []
    allowed = {_citation_key(chunk) for chunk in chunks}
    if any(_citation_key(citation) not in allowed for citation in citations):
        errors.append("UNKNOWN_CITATION")
    answer_source_ids = {
        int(match) for match in re.findall(r"\[(\d+)\]", response)
    }
    if (
        len(citation_ids) != len(citations)
        or len(set(citation_ids)) != len(citation_ids)
        or answer_source_ids != set(citation_ids)
    ):
        errors.append("INVALID_CITATION_REFERENCES")
    elif any(
        source_id < 1
        or source_id > len(chunks)
        or _citation_key(citation) != _citation_key(chunks[source_id - 1])
        for source_id, citation in zip(citation_ids, citations)
    ):
        errors.append("CITATION_SOURCE_MISMATCH")
    return errors


def _status(state: AgentState) -> str:
    """Return SUCCESS, PARTIAL, or FAILED from usable branch evidence."""
    routes = state["routes"]
    if not routes:  # router failure
        return "FAILED"

    if state.get("response_error"):
        return "FAILED"

    source_routes = [route for route in routes if route in {"RAG", "MCP"}]
    if not source_routes:  # REJECT and CLARIFY are valid terminal outcomes.
        return "SUCCESS"

    failed = []
    if "RAG" in source_routes and (
        state.get("rag_error") or not state.get("retrieved_chunks")
    ):
        failed.append("RAG")
    if "MCP" in source_routes and (
        state.get("mcp_error") or not state.get("mcp_result")
    ):
        failed.append("MCP")
    if not failed:
        return "SUCCESS"
    if len(source_routes) == 2 and len(failed) == 1:
        return "PARTIAL"
    return "FAILED"


def validate_output(state: AgentState) -> dict:
    """Set status and errors; replace the reply if any check fails."""
    errors = _find_errors(state)
    if not errors:
        return {"execution_status": _status(state), "validation_errors": []}

    logger.warning("Output blocked: %s", ", ".join(errors))
    return {
        "response": UNAVAILABLE_MESSAGE,
        "citations": [],
        "citation_ids": [],
        "partial": False,
        "response_error": "VALIDATION_FAILED",
        "execution_status": "BLOCKED",
        "validation_errors": errors,
    }


__all__ = ["validate_output"]
