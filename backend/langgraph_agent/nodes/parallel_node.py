"""Run the RAG and MCP branches concurrently for combined requests."""

from __future__ import annotations

import asyncio

from ..models.states import AgentState
from .mcp_node import mcp_execution
from .rag_node import rag_retrieval


async def rag_and_mcp(state: AgentState) -> dict:
    """Run independent RAG and MCP work concurrently and merge their updates."""
    rag_update, mcp_update = await asyncio.gather(
        asyncio.to_thread(rag_retrieval, state),
        mcp_execution(state),
    )
    return {**rag_update, **mcp_update}


__all__ = ["rag_and_mcp"]
