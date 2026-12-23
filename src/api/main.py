"""
STEP 7a: FastAPI backend wrapping the multi-agent GraphRAG pipeline.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agents.graph_rag_agent import ask

app = FastAPI(
    title="GraphRAG Enterprise Knowledge Engine",
    description="GraphRAG + Multi-Agent system combining knowledge graph traversal and vector search.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    search_type: str
    context: str
    answer: str
    verification: str


@app.get("/")
def root():
    return {"status": "ok", "message": "GraphRAG API is running. See /docs for usage."}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    result = ask(request.query)
    return QueryResponse(
        query=request.query,
        search_type=result["search_type"],
        context=result["context"],
        answer=result["answer"],
        verification=result["verification"],
    )