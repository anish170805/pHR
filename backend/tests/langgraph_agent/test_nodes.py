import asyncio

from langgraph_agent.models.context import build_agent_context, build_initial_state
from langgraph_agent.nodes.mcp_node import mcp_execution
from langgraph_agent.nodes.rag_node import rag_retrieval


def make_state(message, history=None, employee_id="E102", role="employee"):
    ctx = build_agent_context(
        employee_id=employee_id, role=role, permissions=[],
        conversation_id="test", channel="text",
    )
    return build_initial_state(ctx, message, history)


def show_rag(message, history=None):
    out = rag_retrieval(make_state(message, history))
    files = [c["source_file"] for c in out["retrieved_chunks"]]
    print(f"\nRAG: {message}\n  error={out['rag_error']} files={files}")


async def show_mcp(message, employee_id="E102", role="employee"):
    out = await mcp_execution(make_state(message, employee_id=employee_id, role=role))
    print(f"\nMCP ({employee_id}/{role}): {message}\n  {out}")


async def main():
    show_rag("How many earned leave days can be carried forward?")
    show_rag("What about sick leave?",
             [{"role": "user", "content": "Can casual leave be carried forward?"}])
    show_rag("What is the pet insurance policy?")

    await show_mcp("How many casual leaves do I have left?")
    await show_mcp("Show E103's leave balance", employee_id="E105", role="hr")
    await show_mcp("What is the status of my IT ticket?")


asyncio.run(main())
