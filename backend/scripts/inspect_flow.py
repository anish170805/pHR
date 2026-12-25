#!/usr/bin/env python
import asyncio
import os, sys
os.chdir(r'D:\pHR\backend')
sys.path.insert(0, '.')

from langgraph_agent.context import build_agent_context, build_initial_state
from langgraph_agent.nodes.fixed_response import fixed_response
from langgraph_agent.nodes.mcp_node import mcp_execution
from langgraph_agent.nodes.output_validation_node import validate_output
from langgraph_agent.nodes.response_node import generate_response
from langgraph_agent import routing
from langgraph_agent.schema import RouteDecision

async def inspect_message(message, employee_id="E101", role="employee"):
    """Run one full message through the graph and show every step."""
    print("\n" + "="*60)
    print(f"MESSAGE: {message}")
    print(f"EMPLOYEE: {employee_id}/{role}")
    print("="*60)

    # 1. Build initial state
    ctx = build_agent_context(
        employee_id=employee_id,
        role=role,
        permissions=[],
        conversation_id="inspect",
        channel="text",
    )
    state = build_initial_state(ctx, message)
    print(f"\n--- Initial state routes: {state['routes']}")

    # 2. Run intent router
    router_result = routing.intent_router(state)
    print(f"\n--- ROUTER ---")
    print(f"routes:        {router_result['routes']}")
    print(f"reason:        {router_result['routing_reason']}")
    print(f"route keys:    {list(router_result.keys())}")

    # 3. Run MCP execution (if MCP in routes)
    mcp_tool = None
    mcp_args = None
    mcp_result_data = None
    mcp_error = None
    if "MCP" in router_result["routes"]:
        print(f"\n--- MCP EXECUTION ---")
        mcp_state = {**state, "employee_id": employee_id, "role": role}
        mcp_out = await mcp_execution(mcp_state)
        mcp_tool = mcp_out.get("tool_call", {}).get("tool") if mcp_out.get("tool_call") else None
        mcp_args = mcp_out.get("tool_call", {}).get("args") if mcp_out.get("tool_call") else None
        mcp_result_data = mcp_out.get("mcp_result")
        mcp_error = mcp_out.get("mcp_error")
        print(f"tool called:       {mcp_tool}")
        print(f"tool args:         {mcp_args}")
        print(f"mcp_result data:   {mcp_result_data}")
        print(f"mcp_error:         {mcp_error}")

        # Update state with MCP results
        state["tool_call"] = mcp_out.get("tool_call")
        state["mcp_result"] = mcp_out.get("mcp_result")
        state["mcp_error"] = mcp_out.get("mcp_error")

    # 4. Run RAG retrieval (if RAG in routes)
    rag_chunks = []
    rag_error = None
    if "RAG" in router_result["routes"]:
        print(f"\n--- RAG RETRIEVAL ---")
        from langgraph_agent.nodes.rag_node import rag_retrieval
        rag_state = {**state, "user_message": state["user_message"]}
        rag_out = rag_retrieval(rag_state)
        rag_chunks = rag_out.get("retrieved_chunks", [])
        rag_error = rag_out.get("rag_error")
        print(f"chunks retrieved:  {len(rag_chunks)}")
        print(f"rag_error:         {rag_error}")

    # 5. Run output validation (skip if empty response would block; just check leaks etc.)
    print(f"\n--- OUTPUT VALIDATION ---")
    # Provide a dummy response so validation doesn't block; we just want to see routing
    test_state = {**state, "response": "test response", "citations": []}
    val_out = validate_output(test_state)
    print(f"execution_status: {val_out.get('execution_status')}")
    print(f"validation_errors: {val_out.get('validation_errors')}")

    # 6. Run response generation (if not blocked by validation errors on real content)
    routes = router_result["routes"]
    print(f"\n--- ROUTE ANALYSIS ---")
    print(f"Final routes:    {routes}")
    has_rag = "RAG" in routes
    has_mcp = "MCP" in routes
    has_terminal = routes in (["REJECT"], ["CLARIFY"], [])
    print(f"has RAG:         {has_rag}")
    print(f"has MCP:         {has_mcp}")
    print(f"has terminal:    {has_terminal}")

    # 7. Show fixed_response if terminal
    if "REJECT" in router_result["routes"] or "CLARIFY" in router_result["routes"] or not routes:
        print(f"\n--- FIXED RESPONSE ---")
        term_state = {**state, "routes": router_result["routes"]}
        term = fixed_response(term_state)
        print(f"terminal reply:  {term['response']}")
        print(f"terminal cites:  {term['citations']}")

    # 8. Final summary
    print(f"\n--- SUMMARY ---")
    print(f"Router routes:      {router_result['routes']}")
    print(f"Router reason:      {router_result['routing_reason']}")
    print(f"MCP tool:           {mcp_tool}")
    print(f"MCP args:           {mcp_args}")
    print(f"MCP result:         {mcp_result_data}")
    print(f"MCP error:          {mcp_error}")
    print(f"RAG chunks:         {len(rag_chunks)}")
    print(f"RAG error:          {rag_error}")
    print(f"Final execution:    {val_out.get('execution_status')}")


async def main():
    test_cases = [
        ("How many casual leaves do I have?", "E101", "employee"),
        ("Show E103's leave balance", "E103", "employee"),
        ("What's my job title?", "E101", "employee"),
        ("Is casual leave allowed per company policy?", "E101", "employee"),
    ]

    for msg, eid, role in test_cases:
        await inspect_message(msg, eid, role)


if __name__ == "__main__":
    asyncio.run(main())