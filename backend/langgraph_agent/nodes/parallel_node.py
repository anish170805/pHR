"""Run the RAG and MCP branches concurrently for combined requests."""

import asyncio
import inspect

from langchain_core.runnables import RunnableConfig

from ..models.states import AgentState
from .mcp_node import mcp_execution
from .rag_node import rag_retrieval_async as rag_retrieval


async def _run_rag(state: AgentState, config: RunnableConfig | None) -> dict:
    # Keep sync test doubles off the event loop; production is already async.
    if inspect.iscoroutinefunction(rag_retrieval):
        return await rag_retrieval(state, config=config)
    return await asyncio.to_thread(rag_retrieval, state, config=config)


async def rag_and_mcp(
    state: AgentState, *, config: RunnableConfig | None = None
) -> dict:
    """Run independent RAG and MCP work concurrently and merge their updates."""
    rag_update, mcp_update = await asyncio.gather(
        _run_rag(state, config),
        mcp_execution(state, config=config),
    )
    return {**rag_update, **mcp_update}


__all__ = ["rag_and_mcp"]
