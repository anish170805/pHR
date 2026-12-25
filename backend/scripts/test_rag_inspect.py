#!/usr/bin/env python
"""Inspect RAG retrieval for various queries, showing exactly what chunks retrieved (or not)."""
import os, sys
os.chdir(r'D:\pHR\backend')
sys.path.insert(0, '.')

from langgraph_agent.context import build_agent_context, build_initial_state
from langgraph_agent.nodes.rag_node import rag_retrieval

async def test_rag_query(message, employee_id="E101", role="employee"):
    """Test RAG retrieval for one query and show detailed results."""
    print("\n" + "="*70)
    print(f"QUERY: {message}")
    print(f"EMPLOYEE: {employee_id}/{role}")
    print("="*70)

    ctx = build_agent_context(
        employee_id=employee_id,
        role=role,
        permissions=[],
        conversation_id="inspect-rag",
        channel="text",
    )
    state = build_initial_state(ctx, message, conversation_context=[])

    # Run RAG retrieval
    out = rag_retrieval(state)
    chunks = out.get("retrieved_chunks", [])
    rag_error = out.get("rag_error")

    print(f"\n--- RAG RETRIEVAL RESULTS ---")
    print(f"retrieved_chunks: {len(chunks)}")
    print(f"rag_error:        {rag_error}")

    if chunks:
        print(f"\n--- RETRIEVED CHUNKS DETAILS ---")
        for i, chunk in enumerate(chunks, 1):
            print(f"\nChunk #{i}:")
            # Show key metadata fields
            meta_keys = [k for k in chunk.keys() if k not in ('text', 'content', 'chunk_content')]
            for k in meta_keys:
                print(f"  {k}: {chunk.get(k)}")
            # Show text preview (first 200 chars)
            text = chunk.get("text", chunk.get("content", ""))
            print(f"  text preview: {text[:200]}...")
    else:
        print(f"\n--- NO CHUNKS RETRIEVED ---")
        print(f"This means the query didn't match any policy documents,")
        print(f"or the query was outside the allowed scope for the user's role.")
        print(f"rag_error indicates the reason: {rag_error}")

    # Also show the state fields that matter
    print(f"\n--- STATE FIELDS ---")
    print(f"routes:                {state.get('routes')}")
    print(f"rag_error (in state):  {state.get('rag_error')}")
    print(f"retrieved_chunks (in state): {len(state.get('retrieved_chunks', []))}")

    print("\n" + "-"*70)


async def main():
    # Queries to test, including the case that showed no chunks earlier
    test_queries = [
        # Case that showed no chunks earlier (policy query outside scope or role filter)
        "How many casual leaves can be carried forward?",
        # Other policy queries
        "What is the company's paternity leave policy?",
        "What are the eligibility requirements for sick leave?",
        "What is the procedure for applying for earned leave?",
        # Employee-specific queries that should use MCP, not RAG
        "How many sick leaves do I have left?",
        "Show my job title.",
    ]

    # Employees to test with
    test_employees = [
        ("E101", "employee"),
        ("E103", "employee"),
    ]

    for msg in test_queries:
        for eid, role in test_employees:
            await test_rag_query(msg, eid, role)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
