"""
Node functions — each takes AgentState and returns a partial state update.

Nodes in this graph:
  retrieve          → FAISS vector search
  grade_documents   → LLM judges document relevance
  rewrite_query     → LLM rewrites the query if docs are irrelevant
  generate          → LLM generates an answer from retrieved docs
  check_compliance  → rule-based compliance gate (no hardcoded secrets, PII, etc.)
"""

import os
import re
from typing import Any

import anthropic
from .state import AgentState, Document
from retriever.faiss_store import FAISSRetriever

_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
_model  = os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001")
_retriever: FAISSRetriever | None = None


def get_retriever() -> FAISSRetriever:
    global _retriever
    if _retriever is None:
        _retriever = FAISSRetriever()
    return _retriever


# ── Node: retrieve ────────────────────────────────────────────────────────────

def retrieve(state: AgentState) -> dict:
    """Search the FAISS index for documents relevant to the query."""
    docs = get_retriever().search(state["query"], k=5)
    return {
        "documents": docs,
        "retrieval_attempted": True,
    }


# ── Node: grade_documents ─────────────────────────────────────────────────────

def grade_documents(state: AgentState) -> dict:
    """
    LLM grades retrieved documents for relevance.
    Returns relevance: "relevant" | "partial" | "irrelevant"
    """
    if not state["documents"]:
        return {"relevance": "irrelevant", "route": "end"}

    context = "\n\n".join(d["text"] for d in state["documents"][:3])
    prompt = f"""Does the following documentation context contain information useful for answering this question?

Question: {state["query"]}

Context:
{context}

Respond with exactly one word:
- "relevant" if the context directly answers the question
- "partial" if the context is related but incomplete
- "irrelevant" if the context does not help answer the question"""

    message = _client.messages.create(
        model=_model,
        max_tokens=8,
        messages=[{"role": "user", "content": prompt}],
    )
    verdict = message.content[0].text.strip().lower()
    if verdict not in ("relevant", "partial", "irrelevant"):
        verdict = "partial"

    route = "generate" if verdict in ("relevant", "partial") else "rewrite"
    return {"relevance": verdict, "route": route}


# ── Node: rewrite_query ───────────────────────────────────────────────────────

def rewrite_query(state: AgentState) -> dict:
    """
    Rewrites the query to improve retrieval when initial docs are irrelevant.
    Caps at 2 rewrites to prevent infinite loops.
    """
    if state.get("generation_count", 0) >= 2:
        return {"route": "end", "answer": "No relevant documentation found for this query."}

    prompt = f"""The following question failed to retrieve useful documentation.
Rewrite it to be more specific and likely to match documentation content.

Original question: {state["query"]}

Return only the rewritten question, nothing else."""

    message = _client.messages.create(
        model=_model,
        max_tokens=128,
        messages=[{"role": "user", "content": prompt}],
    )
    rewritten = message.content[0].text.strip()
    return {
        "query": rewritten,
        "documents": [],
        "retrieval_attempted": False,
        "route": "retrieve",
    }


# ── Node: generate ────────────────────────────────────────────────────────────

def generate(state: AgentState) -> dict:
    """Generate an answer grounded in retrieved documentation."""
    context_parts = []
    for i, doc in enumerate(state["documents"], 1):
        context_parts.append(f"[{i}] Source: {doc['source']}\n{doc['text']}")
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""Answer the following question using only the provided documentation context.
If the context does not contain enough information, say so — do not invent details.
Cite sources by their number in brackets.

Context:
{context}

Question: {state["query"]}"""

    message = _client.messages.create(
        model=_model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    generation = message.content[0].text.strip()
    return {
        "generation": generation,
        "generation_count": state.get("generation_count", 0) + 1,
        "route": "check_compliance",
    }


# ── Node: check_compliance ────────────────────────────────────────────────────

# Patterns that trigger compliance blocks.
# Extend this list for your organization's policy requirements.
_BLOCK_PATTERNS = [
    (re.compile(r'(?i)(password|passwd|pwd)\s*=\s*[\'"][^\'"]{4,}[\'"]'),
     "Response contains a hardcoded password pattern."),
    (re.compile(r'(?i)(api_key|apikey|secret_key|access_key)\s*=\s*[\'"][A-Za-z0-9+/]{16,}[\'"]'),
     "Response contains a hardcoded API key pattern."),
    (re.compile(r'(?i)(eval|exec)\s*\(\s*(request|user_input|input|data)'),
     "Response contains potentially dangerous dynamic code execution."),
    (re.compile(r'(?i)(social.security|ssn|credit.card)\b'),
     "Response references sensitive personal data fields."),
]


def check_compliance(state: AgentState) -> dict:
    """
    Rule-based compliance gate. Blocks responses that match policy patterns.
    In production, extend patterns from a YAML policy file.
    """
    text = state.get("generation", "")

    for pattern, reason in _BLOCK_PATTERNS:
        if pattern.search(text):
            return {
                "compliant": False,
                "compliance_reason": reason,
                "answer": f"**Response withheld by compliance gate.**\n\n{reason}\n\nPlease refine your question.",
                "route": "end",
            }

    return {
        "compliant": True,
        "compliance_reason": None,
        "answer": text,
        "route": "end",
    }
