# GraphRAG + Multi-Agent Enterprise Knowledge Engine

A knowledge-graph-powered RAG system that combines Neo4j graph traversal,
vector search, and a multi-agent LangGraph pipeline to answer complex,
multi-hop questions over a document corpus — inspired by Microsoft's
GraphRAG research.

## Why GraphRAG instead of plain RAG?

Plain RAG retrieves chunks by semantic similarity only. It struggles with
questions like *"How does Company X's product relate to Company Y's
research?"* because that answer isn't sitting in one chunk — it's spread
across a chain of relationships. GraphRAG solves this by first building an
explicit knowledge graph of entities and relationships, so the retriever
can traverse connections, not just match embeddings.

## Architecture

```
Raw documents (Wikipedia / arXiv / your own docs)
        │
        ▼
   Chunking (LangChain splitter, 100-word overlap)
        │
        ▼
   Entity/Relationship Extraction (Claude API)
        │
        ├──► NetworkX (local knowledge graph, saved as .graphml)
        └──► Qdrant (vector embeddings)
        │
        ▼
   Multi-Agent Orchestrator (LangGraph)
   ├── Router Agent      — decides local vs global search
   ├── Retriever Agent   — graph traversal + vector search
   ├── Reasoning Agent   — multi-hop inference over retrieved context
   └── Verifier Agent    — checks answer against graph facts
        │
        ▼
   FastAPI backend  →  Streamlit UI
```

> **Note on the graph database**: this project uses NetworkX (a local,
> in-memory Python graph library) instead of a cloud graph database like
> Neo4j. This removes all cloud-account/credential setup for the graph
> layer — the graph is just a file on disk
> (`data/processed/knowledge_graph.graphml`). The extraction logic and
> graph concepts are identical to what you'd do with Neo4j; only the
> storage backend differs. If you want to swap in Neo4j later, only
> `src/graph/networkx_store.py` needs to be replaced.

## Project status

This repo is being built incrementally, step by step. Current progress:

- [x] Step 0 — Environment & account setup
- [x] Step 1 — Data ingestion (Wikipedia collector + chunking)
- [x] Step 2 — Config & secrets management
- [x] Step 3 — Knowledge graph construction (Claude extraction → local NetworkX graph)
- [ ] Step 4 — Community detection & summarization
- [ ] Step 5 — Vector store (Qdrant) setup
- [ ] Step 6 — Multi-agent system (LangGraph)
- [ ] Step 7 — FastAPI + Streamlit UI
- [ ] Step 8 — Deployment

## Setup

### 1. Clone and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Create an Anthropic account

| Service | Purpose | Link |
|---|---|---|
| Anthropic | Entity extraction + reasoning | console.anthropic.com |
| Qdrant Cloud | Vector database (free tier — needed from Step 5 onward, not yet) | cloud.qdrant.io |

### 3. Configure secrets

```bash
cp .env.example .env
# then edit .env and paste in your real Anthropic API key
```

### 4. Run the pipeline so far

```bash
# Step 1: download source documents
python -m src.ingestion.collect_wikipedia

# Step 1b: split into overlapping chunks
python -m src.ingestion.chunk_documents

# Step 3: extract entities/relationships and build the local knowledge graph
python -m src.graph.build_graph
```

After this runs, you'll have `data/processed/knowledge_graph.graphml` —
your knowledge graph, saved locally. You can inspect it quickly with:

```bash
python -c "import networkx as nx; g = nx.read_graphml('data/processed/knowledge_graph.graphml'); print(g.number_of_nodes(), 'entities |', g.number_of_edges(), 'relationships')"
```

Or open the `.graphml` file in a free tool like [Gephi](https://gephi.org)
for a visual view of the graph.

## Tech stack

| Layer | Tool | Why |
|---|---|---|
| LLM | Claude (Anthropic API) | Extraction + reasoning, no local GPU needed |
| Graph DB | NetworkX (local) | Zero setup, no cloud account/credentials needed |
| Vector DB | Qdrant | Lightweight, generous free tier |
| Orchestration | LangGraph | Production-grade multi-agent state machines |
| Backend | FastAPI | Async, typed, familiar if you know NestJS |
| UI | Streamlit | Fast to build a usable demo |

## Notes on cost

Every heavy compute step (LLM calls, embeddings) runs against cloud APIs,
so this runs fine on a CPU-only laptop. The only cost is Anthropic API
usage — a first pass over ~10 Wikipedia articles chunked into ~50-80
pieces costs a small fraction of a dollar.
