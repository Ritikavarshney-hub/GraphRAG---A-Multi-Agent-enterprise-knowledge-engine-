# GraphRAG + Multi-Agent Knowledge Engine

A question-answering system that combines a **knowledge graph**, **vector search** and a
**multi-agent LangGraph pipeline**, inspired by Microsoft's GraphRAG research.

Plain RAG retrieves text chunks that look similar to the question. It struggles with questions whose
answer is spread across several connected facts, and with broad questions about a whole topic.
This project builds an explicit graph of entities and relationships, groups it into communities, and
lets an agent choose between fact-level and theme-level retrieval.

## What has been built

| | |
|---|---|
| Source corpus | 10 Wikipedia articles on AI topics, split into 519 chunks |
| Knowledge graph | **3,223 entities** and **4,214 relationships**, extracted by Llama 3.3 70B |
| Communities | **115 communities** (Louvain, size ≥ 3), each with an LLM-written summary |
| Agents | Router → Retriever → Reasoner → Verifier (LangGraph) |
| Interfaces | FastAPI endpoint and Streamlit UI |

The built graph, communities and summaries are committed in `data/processed/`, so you can
explore them without re-running extraction.

## Architecture

```
Wikipedia articles (Action API)
        │
        ▼
   Chunking (LangChain RecursiveCharacterTextSplitter, 150-character overlap)
        │
        ├──► Entity/relationship extraction (Llama 3.3 70B via Groq, JSON output)
        │          │
        │          ▼
        │    NetworkX knowledge graph (.graphml)
        │          │
        │          ▼
        │    Louvain community detection → LLM community summaries
        │
        └──► all-MiniLM-L6-v2 embeddings → Qdrant
                   │
                   ▼
   Multi-agent pipeline (LangGraph)
   ├── Router    – classifies the question as "local" (specific fact) or "global" (broad theme)
   ├── Retriever – local: vector search + graph facts for entities found in the retrieved chunks
   │               global: the most relevant community summaries
   ├── Reasoner  – answers using only the retrieved context
   └── Verifier  – checks the answer against that context and flags unsupported claims
                   │
                   ▼
        FastAPI backend  ·  Streamlit UI
```

The graph is stored with NetworkX as a local `.graphml` file instead of a graph database such as
Neo4j, so the graph layer needs no account or server. Swapping in Neo4j would mean replacing
`src/graph/networkx_store.py`.

## Tech stack

| Layer | Tool |
|---|---|
| LLM | Llama 3.3 70B via the Groq API (extraction, summaries and all four agents) |
| Knowledge graph | NetworkX (`MultiDiGraph`, saved as GraphML) |
| Community detection | Louvain (`python-louvain`) |
| Embeddings | Sentence-Transformers `all-MiniLM-L6-v2` (384 dimensions) |
| Vector store | Qdrant Cloud |
| Orchestration | LangGraph |
| API / UI | FastAPI / Streamlit |

## Project structure

```
src/
  config.py                    settings loaded from .env
  ingestion/   collect_wikipedia.py, chunk_documents.py
  graph/       extract_entities.py, networkx_store.py, build_graph.py,
               community_detection.py, summarize_communities.py
  retrieval/   embeddings.py, qdrant_store.py, build_vector_store.py, search_test.py
  agents/      tools.py, graph_rag_agent.py
  api/         main.py   (FastAPI)
  ui/          app.py    (Streamlit)
data/
  processed/   knowledge_graph.graphml, communities.json, community_summaries.json,
               processed_chunk_ids.txt
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your Groq and Qdrant keys
```

You need a free [Groq](https://console.groq.com) API key and a
[Qdrant Cloud](https://cloud.qdrant.io) cluster (the free tier is enough).

## Running

Run every command from the repository root.

```bash
# 1. Data: download articles and split them into chunks
python -m src.ingestion.collect_wikipedia
python -m src.ingestion.chunk_documents

# 2. Knowledge graph (skips chunks already listed in processed_chunk_ids.txt)
python -m src.graph.build_graph
python -m src.graph.community_detection
python -m src.graph.summarize_communities

# 3. Vector store
python -m src.retrieval.build_vector_store

# 4. Ask a question
python -m src.agents.graph_rag_agent "Who founded OpenAI?"

# 5. API and UI
uvicorn src.api.main:app --reload       # docs at http://localhost:8000/docs
streamlit run src/ui/app.py
```

Step 2 can be skipped, because its outputs are already in `data/processed/`. Steps 1 and 3 are
still needed for vector search, since the chunk file (`chunks.jsonl`) is not committed.

## API

`POST /query` with `{"query": "..."}` returns the search type (local or global), the answer, the
verifier's assessment and the retrieved context. `GET /health` is a health check.

## Limitations and next steps

- **No quantitative evaluation yet.** The next step is a small benchmark comparing plain vector RAG
  with this pipeline on local and global questions.
- Entities are matched to the graph by exact name, so variants such as "OpenAI" and "OpenAI Inc."
  can become separate nodes.
- The verifier reports problems but does not trigger a retry or change the answer.
- The corpus is small (10 articles) and covers a single domain.
