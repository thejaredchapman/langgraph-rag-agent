# LangGraph RAG Agent

A production-grade agentic RAG pipeline built with LangGraph. Demonstrates the key patterns for multi-step LLM workflows: state management, conditional routing, document grading, query rewriting, and compliance gating.

## Graph topology

```
[START] → retrieve → grade_documents ──► generate → check_compliance → [END]
                          │                                 
                          └──► rewrite_query ──► retrieve (retry, max 2x)
                          │
                          └──► [END] (no docs found)
```

### Nodes

| Node | What it does |
|------|-------------|
| `retrieve` | FAISS vector search over indexed docs |
| `grade_documents` | LLM judges whether retrieved docs answer the query |
| `rewrite_query` | Rewrites the query if docs are irrelevant; caps at 2 retries |
| `generate` | Generates a grounded answer from retrieved context |
| `check_compliance` | Rule-based gate — blocks responses with hardcoded credentials, PII patterns, dangerous eval() |

### Key LangGraph concepts

- `StateGraph` with typed `TypedDict` state — every node receives and returns the same schema
- `add_conditional_edges` — routing decisions are pure functions on state
- `compile()` — produces a `Runnable` compatible with LCEL and async streaming
- `astream_events()` — per-node observability without extra instrumentation

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env  # add your ANTHROPIC_API_KEY and OPENAI_API_KEY

# Index some docs
python ingest.py --docs-dir ./your-docs --repo my-repo

# Run interactively
python example.py "How do I authenticate API requests?"

# Or run as API
python app.py
# POST http://localhost:8000/ask  {"query": "..."}
```

## Project structure

```
langgraph-rag-agent/
├── agent/
│   ├── graph.py     # StateGraph definition + conditional edges
│   ├── nodes.py     # Node functions (retrieve, grade, rewrite, generate, comply)
│   ├── state.py     # AgentState TypedDict schema
│   └── __init__.py
├── retriever/
│   └── faiss_store.py   # FAISS retrieval + L2-normalized embeddings
├── ingest.py        # CLI: chunk docs → embed → FAISS index
├── app.py           # FastAPI server
├── example.py       # Interactive CLI with execution trace
└── data/            # FAISS index (gitignored)
```

## How this relates to ask-the-docs

This project rebuilds the [ask-the-docs](https://github.com/thejaredchapman/ask-the-docs) sub-agent routing architecture using LangGraph instead of a custom LLM classifier. The patterns are equivalent:

| ask-the-docs | langgraph-rag-agent |
|-------------|---------------------|
| Custom LLM classifier (4 routes) | `grade_documents` node + conditional edges |
| Manual retry logic | `rewrite_query` node with `generation_count` cap |
| Compliance gate (Python regex) | `check_compliance` node |
| FastMCP server | FastAPI `/ask` endpoint |
| Docker + Gunicorn | `app.py` + uvicorn |

The LangGraph version makes the routing logic explicit in the graph topology rather than embedded in application code, which makes it easier to inspect, test, and extend.

## Built by

[Jared Chapman](https://thejaredchapman.com) — github.com/thejaredchapman
