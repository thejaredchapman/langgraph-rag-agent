"""
Agent state schema — the typed dict that flows through every node in the graph.

Every node receives the current state and returns a partial update.
LangGraph merges the update into the state before calling the next node.
"""

from typing import TypedDict, List, Optional, Annotated
import operator


class Document(TypedDict):
    text: str
    source: str
    score: float


class AgentState(TypedDict):
    # Input
    query: str

    # Retrieval
    documents: List[Document]
    retrieval_attempted: bool

    # Routing
    route: str          # "generate" | "rewrite" | "end"
    relevance: str      # "relevant" | "partial" | "irrelevant"

    # Generation
    generation: str
    generation_count: int

    # Compliance
    compliant: bool
    compliance_reason: Optional[str]

    # Output
    answer: str
