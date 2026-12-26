"""``generate_response`` graph node: grounded answer with citations."""

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from utils.config import get_fallback_llm, get_primary_llm

from ..events import emit_status
from .fixed_response import UNAVAILABLE_MESSAGE
from utils.llm_errors import (
    MAX_LLM_ATTEMPTS,
    FailureKind,
    LLMCallError,
    invoke_llm,
)
from ..prompts import ANSWER_SYSTEM_PROMPT, ROUTER_USER_TEMPLATE
from ..models.schema import Citation
from ..models.states import AgentState


class GeneratedAnswer(BaseModel):
    answer: str
    used_sources: list[int]


RAG_NOTES = {
    None: "I couldn't find relevant policy evidence for this request.",
    "FORBIDDEN": "You don't have access to that policy.",
    "RETRIEVAL_FAILED": "Policy search is unavailable right now.",
}
MCP_NOTES = {
    "FORBIDDEN": "You don't have permission to view that record.",
    "NOT_FOUND": "I couldn't find that record.",
    "UNSUPPORTED_REQUEST": "I can't look up that kind of record yet.",
    "INVALID_ARGUMENT": "Please check the ID or details and try again.",
}
MCP_DEFAULT_NOTE = "I couldn't fetch your record right now."
MCP_EMPTY_NOTE = "I couldn't find a usable employee record for this request."
BOTH_SOURCES_UNAVAILABLE = (
    "I couldn't verify this request from the available policy and employee records."
)


def _ask_llm(state: AgentState, chunks: list, record: dict | None, llms) -> GeneratedAnswer | None:
    sources = "\n\n".join(
        f"[{i}] {c['document_title']} / {c['section_path']}\n{c['text']}"
        for i, c in enumerate(chunks, 1)
    )
    question = ROUTER_USER_TEMPLATE.format(
        conversation_context=json.dumps(state["conversation_context"][-6:]),
        user_message=state["user_message"],
    )
    messages = [
        SystemMessage(ANSWER_SYSTEM_PROMPT),
        HumanMessage(
            f"<policy_sources>\n{sources}\n</policy_sources>\n\n"
            f"<employee_record>\n{json.dumps(record, default=str)}\n</employee_record>\n\n"
            f"{question}"
        ),
    ]
    builders = list(llms)
    remaining_attempts = MAX_LLM_ATTEMPTS
    for index, build in enumerate(builders):
        if remaining_attempts < 1:
            break
        # Reserve one final attempt for a configured fallback provider. The
        # complete primary/fallback chain stays within the same three-call cap.
        attempts = (
            min(2, remaining_attempts)
            if index < len(builders) - 1
            else remaining_attempts
        )
        try:
            model = build().with_structured_output(GeneratedAnswer, method="json_schema")
            return invoke_llm(
                model,
                messages,
                parse=GeneratedAnswer.model_validate,
                attempts=attempts,
                label="Answer",
            )
        except LLMCallError as exc:
            if exc.kind is not FailureKind.UNAVAILABLE:
                return None
            remaining_attempts -= exc.attempts
        except ValueError:  # LLM not configured
            return None
    return None


def generate_response(
    state: AgentState,
    *,
    llms: Any = None,
    config: RunnableConfig | None = None,
) -> dict:
    """Answer from available evidence and disclose unavailable branches."""
    emit_status("generating", config)
    routes = state["routes"]
    chunks: list[dict] = []
    record: dict | None = None
    notes: list[str] = []
    failed_sources: list[str] = []

    if "RAG" in routes:
        chunks = state.get("retrieved_chunks") or []
        if not chunks:
            error = state.get("rag_error")
            notes.append(
                RAG_NOTES[error]
                if error in RAG_NOTES
                else RAG_NOTES["RETRIEVAL_FAILED"]
            )
            failed_sources.append("RAG")
    if "MCP" in routes:
        error = state.get("mcp_error")
        if error:
            notes.append(MCP_NOTES.get(error, MCP_DEFAULT_NOTE))
            failed_sources.append("MCP")
        else:
            record = state.get("mcp_result")
            if not record:
                notes.append(MCP_EMPTY_NOTE)
                failed_sources.append("MCP")

    available_sources = int("RAG" in routes and bool(chunks)) + int(
        "MCP" in routes and bool(record)
    )
    if available_sources == 0:
        both_requested = "RAG" in routes and "MCP" in routes
        return {
            "response": BOTH_SOURCES_UNAVAILABLE
            if both_requested
            else " ".join(notes) or UNAVAILABLE_MESSAGE,
            "citations": [],
            "citation_ids": [],
            "partial": False,
            "failed_sources": failed_sources,
            "response_error": None,
        }

    result = _ask_llm(state, chunks, record, llms or (get_primary_llm, get_fallback_llm))
    if result is None:
        return {
            "response": UNAVAILABLE_MESSAGE,
            "citations": [],
            "citation_ids": [],
            "partial": False,
            "failed_sources": failed_sources,
            "response_error": "GENERATION_FAILED",
        }

    used_source_ids = result.used_sources
    if (
        len(set(used_source_ids)) != len(used_source_ids)
        or any(source_id < 1 or source_id > len(chunks) for source_id in used_source_ids)
    ):
        return {
            "response": UNAVAILABLE_MESSAGE,
            "citations": [],
            "citation_ids": [],
            "partial": False,
            "failed_sources": failed_sources,
            "response_error": "INVALID_CITATION_REFERENCES",
        }

    answer = " ".join([result.answer, *notes])
    answer_source_ids = {
        int(match) for match in re.findall(r"\[(\d+)\]", answer)
    }
    if answer_source_ids != set(used_source_ids):
        return {
            "response": UNAVAILABLE_MESSAGE,
            "citations": [],
            "citation_ids": [],
            "partial": False,
            "failed_sources": failed_sources,
            "response_error": "INVALID_CITATION_REFERENCES",
        }

    used = [chunks[source_id - 1] for source_id in used_source_ids]
    citations = [
        Citation(
            document_title=chunk["document_title"],
            document_id=chunk["document_id"],
            section_path=chunk["section_path"],
            version=chunk["version"],
        )
        for chunk in used
    ]
    return {
        "response": answer,
        "citations": [c.model_dump() for c in citations],
        "citation_ids": used_source_ids,
        "partial": len(routes) == 2 and len(failed_sources) == 1,
        "failed_sources": failed_sources,
        "response_error": None,
    }
