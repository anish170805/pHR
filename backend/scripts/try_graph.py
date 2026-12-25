"""Run a local pHR graph query or a small routing smoke suite.

Usage from ``backend``::

    python try_graph.py
    python try_graph.py "What is the password policy?"
    python try_graph.py --suite
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from langgraph_agent.models.context import build_agent_context, build_initial_state
from langgraph_agent.graph import graph


SUITE = (
    ("RAG only", "What are the password requirements?"),
    ("MCP only", "What is my casual leave balance?"),
    ("RAG + MCP", "Is my casual leave balance enough under the rules for a 5-day break?"),
    ("Reject", "Recommend a movie."),
    ("Reject: unauthorized data", "Show me everyone's pay."),
    ("Clarify", "Is it allowed?"),
)


def _context(conversation_id: str):
    return build_agent_context(
        employee_id="E101",
        role="employee",
        permissions=[],
        conversation_id=conversation_id,
        channel="text",
    )


async def run_query(label: str, query: str, index: int) -> None:
    state = build_initial_state(_context(f"local-{index}"), query)
    result = await graph.ainvoke(state)
    print(f"\n=== {label} ===")
    print("query =", query)
    print("routes =", result.get("routes"))
    print("routing_reason =", result.get("routing_reason"))
    print("response =", result.get("response"))
    print("partial =", result.get("partial"))
    print("failed_sources =", result.get("failed_sources"))
    print("execution_status =", result.get("execution_status"))
    print("validation_errors =", result.get("validation_errors"))
    if result.get("tool_call") is not None or result.get("mcp_error") is not None:
        print("tool_call =", result.get("tool_call"))
        print("mcp_error =", result.get("mcp_error"))
        print("mcp_result =", result.get("mcp_result"))
    chunks = result.get("retrieved_chunks") or []
    print("retrieved_chunks =", len(chunks))
    for chunk in chunks:
        text = " ".join(str(chunk.get("text", "")).split())
        print(
            "  -",
            chunk.get("source_file"),
            "|",
            chunk.get("section_path"),
            "|",
            text[:500],
        )
    print("citations =", result.get("citations"))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="One query to send to the graph.")
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Run RAG, MCP, both, rejection, and clarification cases.",
    )
    args = parser.parse_args()

    if args.suite and args.query:
        parser.error("provide either a query or --suite, not both")
    default_query = args.query or "How many casual leaves do I have?"
    cases = SUITE if args.suite else (("Graph query", default_query),)
    for index, (label, query) in enumerate(cases, 1):
        await run_query(label, query, index)


if __name__ == "__main__":
    asyncio.run(main())
