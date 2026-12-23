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
| Source corpus | 10 Wikipedia articles on AI topics (519 chunks when the graph was built) |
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
        ├──► Entity/relationship extraction (LLM via Groq, JSON output)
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
| LLM | Groq API, model set by `LLM_MODEL` (default `qwen/qwen3.8-27b`). The committed graph and summaries were built with Llama 3.3 70B, which Groq has since retired. |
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
  evaluation/  run_eval.py   (benchmark: GraphRAG vs plain vector RAG)
  api/         main.py   (FastAPI)
  ui/          app.py    (Streamlit)
data/
  processed/   knowledge_graph.graphml, communities.json, community_summaries.json,
               processed_chunk_ids.txt
  eval/        questions.json (30-question benchmark), results/
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your Groq and Qdrant keys
```

You need a free [Groq](https://console.groq.com) API key and a Qdrant instance: either a
[Qdrant Cloud](https://cloud.qdrant.io) cluster (the free tier is enough) or a local Qdrant server
(set `QDRANT_URL=http://localhost:6333`).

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

# 6. Benchmark: GraphRAG vs plain vector RAG (resumable if Groq's daily limit is hit)
python -m src.evaluation.run_eval
```

Step 2 can be skipped, because its outputs are already in `data/processed/`. Steps 1 and 3 are
still needed for vector search, since the chunk file (`chunks.jsonl`) is not committed. Note that
step 1 downloads the current versions of the articles, while the committed graph was built from
earlier versions, so the two can differ slightly.

## API

`POST /query` with `{"query": "..."}` returns the search type (local or global), the answer, the
verifier's assessment and the retrieved context. `GET /health` is a health check.

## Evaluation

`src/evaluation/run_eval.py` compares the pipeline with a **plain vector-RAG baseline** on a
32-question benchmark (`data/eval/questions.json`): 20 fact questions (3 of them multi-hop, needing
facts from two articles) and 12 broad theme questions, each with a reference answer written from the
article text.

- Both systems use the same model (`qwen/qwen3.8-27b`) and the same answer prompt, so only retrieval
  differs. The baseline answers from the top 4 Qdrant chunks; GraphRAG routes each question and adds
  graph facts or community summaries.
- Answers are graded by a **different model** (`openai/gpt-oss-120b`) against the reference answer
  (correctness) and against the retrieved context (grounded), plus a deterministic keyword-recall check.
- The verifier agent was not run, because it never changes the answer.

### Results (30 of 32 questions; the last two were stopped by Groq's daily request limit)

| Questions | System | Correctness | Grounded | Keyword recall | LLM calls | Input tokens |
|---|---|---|---|---|---|---|
| All (30) | vector RAG | **0.68** | 0.98 | **0.79** | 1 | 470 |
| All (30) | GraphRAG | 0.63 | 1.00 | 0.74 | 2 | 756 |
| Fact (20) | vector RAG | **0.83** | 1.00 | 0.89 | 1 | 505 |
| Fact (20) | GraphRAG | 0.78 | 1.00 | 0.87 | 2 | 841 |
| Multi-hop (3) | vector RAG | 0.33 | 1.00 | 0.44 | 1 | 533 |
| Multi-hop (3) | GraphRAG | 0.33 | 1.00 | 0.44 | 2 | 941 |
| Theme (10) | vector RAG | **0.40** | 0.95 | 0.58 | 1 | 400 |
| Theme (10) | GraphRAG | 0.35 | 1.00 | 0.48 | 2 | 586 |

The router sent 29 of 30 questions to the intended search type. Full results are in
`data/eval/results/` (`summary.md`, `per_question.csv`, and every answer with its retrieved context
in `cache/`).

### What the results show

1. **GraphRAG did not beat plain vector RAG** on this benchmark, and it used twice the LLM calls and
   about 60% more input tokens. On fact questions the two systems gave the same grades on 19 of 20
   questions; the one difference was a question the router wrongly sent to community summaries.
2. **Graph facts did not solve multi-hop questions.** The retriever looks up graph facts for entities
   found in the retrieved chunks rather than in the question, and takes the first few neighbours
   without ranking them. For "Which co-developer of AlexNet also co-founded OpenAI?" it added facts
   about the Stargate Project and Anduril instead of OpenAI's founders.
3. **Community summaries did not help theme questions.** Both systems scored low on them. In some
   cases, such as "What are the main types of machine learning?", neither system retrieved the
   passage that answers the question, so both said the context was insufficient.
4. **Both systems rarely made unsupported claims** (grounded ≈ 1.0). When the context was
   insufficient, they said so instead of guessing.

Caveats: the benchmark is small, so differences of one or two questions are not significant. The
reference answers are mine and were not checked by a second person, and the grader is an LLM.

## Limitations and next steps

- Look up graph facts for entities named in the question, and rank neighbours by relevance to the
  question, to give multi-hop questions a better chance.
- Retrieve community summaries together with supporting chunks for theme questions.
- Entities are matched to the graph by exact name, so variants such as "OpenAI" and "OpenAI Inc."
  can become separate nodes.
- The verifier reports problems but does not trigger a retry or change the answer.
- The corpus is small (10 articles) and covers a single domain.
- Llama 3.3 70B, which built the committed graph, has been retired by Groq; the agents now default
  to `qwen/qwen3.8-27b` (set `LLM_MODEL` in `.env` to change it).
