"""Run the RAG and MCP branches concurrently for combined requests."""

import asyncio

from langchain_core.runnables import RunnableConfig

from ..models.states import AgentState
from .mcp_node import mcp_execution
from .rag_node import rag_retrieval


async def rag_and_mcp(
    state: AgentState, *, config: RunnableConfig | None = None
) -> dict:
    """Run independent RAG and MCP work concurrently and merge their updates."""
    rag_update, mcp_update = await asyncio.gather(
        asyncio.to_thread(rag_retrieval, state, config=config),
        mcp_execution(state, config=config),
    )
    return {**rag_update, **mcp_update}


__all__ = ["rag_and_mcp"]
