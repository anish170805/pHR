"""LangGraph wiring for the pHR agent.

intent_router -> fixed_response ------------------------> validate_output -> END
              -> ticket -------------------------------> validate_output -> END
              -> rag_retrieval / mcp_execution / rag_and_mcp
                     -> generate_response -------------> validate_output -> END

``mcp_execution`` is async, so run the graph with ``ainvoke``/``astream``.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes.fixed_response import fixed_response
from .nodes.mcp_node import mcp_execution
from .nodes.output_validation_node import validate_output
from .nodes.parallel_node import rag_and_mcp
from .nodes.rag_node import rag_retrieval_async as rag_retrieval
from .nodes.response_node import generate_response
from .nodes.ticket_node import ticket
from .node_logics.routing import intent_router
from .models.states import AgentState

SOURCE_NODES = {"RAG": "rag_retrieval", "MCP": "mcp_execution"}
PARALLEL_ROUTE = frozenset({"RAG", "MCP"})


def route_after_intent(state: AgentState) -> str:
    """Choose exactly the source node(s) requested by the router."""
    routes = frozenset(state["routes"])
    if routes == frozenset({"TICKET"}):
        return "ticket"
    if routes == PARALLEL_ROUTE:
        return "rag_and_mcp"
    if routes == frozenset({"RAG"}):
        return SOURCE_NODES["RAG"]
    if routes == frozenset({"MCP"}):
        return SOURCE_NODES["MCP"]
    # Empty route (router failure), REJECT, CLARIFY, or invalid combination.
    return "fixed_response"


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intent_router", intent_router)
    builder.add_node("fixed_response", fixed_response)
    builder.add_node("ticket", ticket)
    builder.add_node("rag_retrieval", rag_retrieval)
    builder.add_node("mcp_execution", mcp_execution)
    builder.add_node("rag_and_mcp", rag_and_mcp)
    builder.add_node("generate_response", generate_response)
    builder.add_node("validate_output", validate_output)

    builder.add_edge(START, "intent_router")
    builder.add_conditional_edges(
        "intent_router",
        route_after_intent,
        ["fixed_response", "ticket", *SOURCE_NODES.values(), "rag_and_mcp"],
    )
    # Single-source routes continue directly to response generation.
    builder.add_edge("rag_retrieval", "generate_response")
    builder.add_edge("mcp_execution", "generate_response")
    # The combined node awaits both branches before it emits one state update.
    builder.add_edge("rag_and_mcp", "generate_response")
    builder.add_edge("generate_response", "validate_output")
    builder.add_edge("fixed_response", "validate_output")
    builder.add_edge("ticket", "validate_output")
    builder.add_edge("validate_output", END)

    return builder.compile()


graph = build_graph()

__all__ = ["build_graph", "graph", "route_after_intent"]
