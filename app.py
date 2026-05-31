"""
FastAPI server — exposes the LangGraph RAG agent over HTTP.

Routes:
  GET  /health  → liveness
  GET  /repos   → list indexed repos
  POST /ask     → run the agent, return answer + trace
"""

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from agent import rag_agent, AgentState

load_dotenv()

app = FastAPI(title="LangGraph RAG Agent", version="1.0.0")


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str
    route: str
    relevance: str
    compliant: bool
    sources: list[dict]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query is required")

    initial_state: AgentState = {
        "query":               req.query,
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

    result = await rag_agent.ainvoke(initial_state)

    sources = [
        {"source": d["source"], "score": round(d["score"], 3)}
        for d in result.get("documents", [])[:3]
    ]

    return AskResponse(
        answer=result.get("answer", "No answer generated."),
        route=result.get("route", ""),
        relevance=result.get("relevance", ""),
        compliant=result.get("compliant", True),
        sources=sources,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
