#!/usr/bin/env python3
"""
CLI demo — run the LangGraph RAG agent interactively.

Usage:
  python example.py "How do I authenticate API requests?"
  python example.py  # interactive mode
"""

import asyncio
import sys
from dotenv import load_dotenv

load_dotenv()

from agent import rag_agent, AgentState


async def run(query: str) -> None:
    print(f"\nQuery: {query}\n")

    state: AgentState = {
        "query":               query,
        "documents":           [],
        "retrieval_attempted": False,
        "route":               "",
        "relevance":           "",
        "generation":          "",
        "generation_count":    0,
        "compliant":           True,
        "compliance_reason":   None,
        "answer":              "",
    }

    # Stream intermediate states for observability
    print("Graph execution trace:")
    async for event in rag_agent.astream_events(state, version="v2"):
        kind = event.get("event")
        name = event.get("name", "")
        if kind == "on_chain_start" and name not in ("LangGraph", ""):
            print(f"  → {name}")

    # Get final result
    result = await rag_agent.ainvoke(state)

    print(f"\nRelevance: {result.get('relevance', 'n/a')}")
    print(f"Compliant: {result.get('compliant', True)}")
    if result.get("compliance_reason"):
        print(f"Compliance note: {result['compliance_reason']}")
    print(f"\nAnswer:\n{result.get('answer', 'No answer generated.')}")

    sources = result.get("documents", [])[:3]
    if sources:
        print(f"\nSources:")
        for doc in sources:
            print(f"  - {doc['source']} (score: {doc['score']:.3f})")


def main() -> None:
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        asyncio.run(run(query))
    else:
        print("LangGraph RAG Agent — interactive mode (Ctrl+C to exit)\n")
        while True:
            try:
                query = input("Query: ").strip()
                if query:
                    asyncio.run(run(query))
                    print()
            except KeyboardInterrupt:
                print("\nBye.")
                break


if __name__ == "__main__":
    main()
