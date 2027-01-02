"""``rag_retrieval`` graph node: follow-up resolution and bounded retry.

Retrieval, access filtering and result shaping stay in ``..rag``.
"""

import asyncio
import json
import logging
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from utils.config import get_query_rewrite_fallback_llm, get_query_rewrite_llm
from utils.timing import timed_stage

from utils.llm_errors import MAX_LLM_ATTEMPTS, LLMCallError, invoke_llm_chain
from ..events import aemit_status, emit_status
from ..prompts import QUERY_REWRITE_PROMPT, ROUTER_USER_TEMPLATE
from ..node_logics.rag import rag_retrieval_node
from ..models.states import AgentState

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 0.5
CONTEXT_MESSAGES = 6
MAX_QUERY_CHARS = 500


def _parse_query(raw: Any) -> str:
    content = getattr(raw, "content", None)
    if isinstance(content, list):  # Gemini returns content blocks, not a string
        content = "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") == "text")
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("empty rewritten query")
    return content.strip()[:MAX_QUERY_CHARS]


def _search_query(state: AgentState, llm: Any) -> str:
    """Resolve follow-ups; fall back to the raw message if that fails."""
    message = state["user_message"]
    context = state["conversation_context"][-CONTEXT_MESSAGES:]
    if not context:  # nothing to resolve, so no LLM call
        return message

    messages = [
        SystemMessage(QUERY_REWRITE_PROMPT),
        HumanMessage(
            ROUTER_USER_TEMPLATE.format(
                conversation_context=json.dumps(context), user_message=message
            )
        ),
    ]
    builders = (
        (lambda: llm)
        if llm is not None
        else (get_query_rewrite_llm, get_query_rewrite_fallback_llm)
    )
    try:
        return invoke_llm_chain(
            builders,
            messages,
            parse=_parse_query,
            attempts=MAX_LLM_ATTEMPTS,
            label="Query rewrite",
        )
    except LLMCallError:  # LLM not configured or both providers failed
        return message


def rag_retrieval(
    state: AgentState,
    *,
    llm: Any = None,
    retrieve: Any = None,
    config: RunnableConfig | None = None,
) -> dict:
    """Return ``retrieved_chunks`` and ``rag_error`` only."""
    emit_status("searching_policies", config)
    try:
        with timed_stage("query_rewrite"):
            query = _search_query(state, llm)
        search_state = {**state, "user_message": query}

        with timed_stage("rag_retrieval"):
            for attempt in range(1, MAX_ATTEMPTS + 1):
                update = rag_retrieval_node(search_state, retrieve=retrieve)
                # No evidence and permission denials are final; only failures retry.
                if update["rag_error"] != "RETRIEVAL_FAILED" or attempt == MAX_ATTEMPTS:
                    break
                logger.info(
                    "Retrying retrieval (attempt %d/%d).", attempt, MAX_ATTEMPTS
                )
                time.sleep(BACKOFF_SECONDS)
        return update
    except Exception as exc:  # noqa: BLE001 - record branch failure for fan-in
        logger.warning("RAG branch failed unexpectedly: %s", type(exc).__name__)
        return {"retrieved_chunks": [], "rag_error": "RETRIEVAL_FAILED"}


async def rag_retrieval_async(
    state: AgentState,
    *,
    llm: Any = None,
    retrieve: Any = None,
    config: RunnableConfig | None = None,
) -> dict:
    """Async graph node: keep blocking retrieval work off the event loop."""
    await aemit_status("searching_policies", config)
    try:
        with timed_stage("query_rewrite"):
            query = await asyncio.to_thread(_search_query, state, llm)
        search_state = {**state, "user_message": query}

        with timed_stage("rag_retrieval"):
            for attempt in range(1, MAX_ATTEMPTS + 1):
                update = await asyncio.to_thread(
                    rag_retrieval_node, search_state, retrieve=retrieve
                )
                # No evidence and permission denials are final; only failures retry.
                if update["rag_error"] != "RETRIEVAL_FAILED" or attempt == MAX_ATTEMPTS:
                    break
                logger.info(
                    "Retrying retrieval (attempt %d/%d).", attempt, MAX_ATTEMPTS
                )
                await asyncio.sleep(BACKOFF_SECONDS)
        return update
    except Exception as exc:  # noqa: BLE001 - record branch failure for fan-in
        logger.warning("RAG branch failed unexpectedly: %s", type(exc).__name__)
        return {"retrieved_chunks": [], "rag_error": "RETRIEVAL_FAILED"}


__all__ = ["rag_retrieval", "rag_retrieval_async"]
