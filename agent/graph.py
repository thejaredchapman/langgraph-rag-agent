"""
LangGraph StateGraph — the agentic RAG pipeline.

Graph topology:

  [START]
     │
     ▼
  retrieve ──────────────────────────────┐
     │                                   │
     ▼                                   │ (route: "retrieve" after rewrite)
  grade_documents                        │
     │                                   │
     ├─ route: "generate" ──► generate   │
     │                            │      │
     ├─ route: "rewrite"  ──► rewrite ───┘
     │                            │
     │                  (route: "end" if max rewrites)
     │                            │
     ▼                            ▼
  check_compliance              [END]
     │
     ▼
  [END]

Key LangGraph concepts used:
  - StateGraph with typed TypedDict state
  - add_conditional_edges for routing decisions
  - Separate node functions, each a pure state transform
  - compile() produces a Runnable compatible with LCEL chains
"""

from langgraph.graph import StateGraph, END, START

from .state import AgentState
from .nodes import (
    retrieve,
    grade_documents,
    rewrite_query,
    generate,
    check_compliance,
)


def _route_after_grade(state: AgentState) -> str:
    """Conditional edge: route based on document relevance grade."""
    return state.get("route", "end")


def _route_after_rewrite(state: AgentState) -> str:
    """Conditional edge: either retry retrieval or end if max rewrites hit."""
    return state.get("route", "end")


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("retrieve",         retrieve)
    graph.add_node("grade_documents",  grade_documents)
    graph.add_node("rewrite_query",    rewrite_query)
    graph.add_node("generate",         generate)
    graph.add_node("check_compliance", check_compliance)

    # Entry point
    graph.add_edge(START, "retrieve")

    # retrieve → grade always
    graph.add_edge("retrieve", "grade_documents")

    # grade → conditional: generate or rewrite
    graph.add_conditional_edges(
        "grade_documents",
        _route_after_grade,
        {
            "generate": "generate",
            "rewrite":  "rewrite_query",
            "end":       END,
        },
    )

    # rewrite → conditional: retry retrieve or end
    graph.add_conditional_edges(
        "rewrite_query",
        _route_after_rewrite,
        {
            "retrieve": "retrieve",
            "end":      END,
        },
    )

    # generate → compliance check always
    graph.add_edge("generate", "check_compliance")

    # compliance → end always
    graph.add_edge("check_compliance", END)

    return graph


# Compiled graph — use this as a Runnable
rag_agent = build_graph().compile()
