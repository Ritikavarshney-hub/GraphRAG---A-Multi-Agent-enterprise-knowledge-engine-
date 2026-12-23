"""
STEP 6: Multi-agent GraphRAG pipeline, built with LangGraph.

Four agents, wired as a state machine:

  ROUTER      -> classifies the query as "local" (specific fact) or
                 "global" (broad theme) search.
  RETRIEVER   -> gathers context: vector search + graph neighbor facts
                 for local queries, or community summaries for global
                 queries.
  REASONER    -> synthesizes a final answer from the retrieved context.
  VERIFIER    -> checks the answer's claims against the retrieved facts
                 and flags anything that isn't well-supported.

Run:
    python -m src.agents.graph_rag_agent "your question here"
"""

import sys
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from groq import Groq

from src.config import settings
from src.agents.tools import vector_search, graph_neighbors, find_matching_entities, global_search

client = Groq(api_key=settings.groq_api_key)
MODEL_NAME = "llama-3.3-70b-versatile"


class GraphRAGState(TypedDict):
    query: str
    search_type: str
    context: str
    answer: str
    verification: str


def call_llm(prompt: str, max_tokens: int = 500) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


# --- Node 1: Router ---------------------------------------------------

def router_node(state: GraphRAGState) -> dict:
    prompt = f"""Classify this question as either "local" or "global":
- "local": asks about a specific entity, fact, or relationship (e.g. "What is X?", "Who founded Y?")
- "global": asks about broad themes, summaries, or patterns across a whole topic (e.g. "What are the main themes in...", "How does the field of X relate to Y overall?")

Question: {state['query']}

Respond with ONLY one word: local or global"""

    result = call_llm(prompt, max_tokens=10).lower().strip()
    search_type = "global" if "global" in result else "local"
    print(f"  [router] classified as: {search_type}")
    return {"search_type": search_type}


# --- Node 2: Retriever --------------------------------------------------

def retriever_node(state: GraphRAGState) -> dict:
    query = state["query"]

    if state["search_type"] == "global":
        results = global_search(query, top_k=3)
        context_parts = [
            f"[Community, {r['size']} entities, relevance={r['score']:.2f}]\n{r['summary']}"
            for r in results
        ]
        print(f"  [retriever] pulled {len(results)} community summaries")
    else:
        chunks = vector_search(query, top_k=4)
        context_parts = [f"[Document excerpt, score={c['score']:.2f}]\n{c['text'][:500]}" for c in chunks]

        # Also pull structured graph facts for any entities mentioned in the
        # retrieved text — this is what makes it GraphRAG rather than plain RAG.
        combined_text = " ".join(c["text"] for c in chunks)
        entities = find_matching_entities(combined_text, max_matches=3)
        for entity in entities:
            facts = graph_neighbors(entity, max_neighbors=6)
            if facts:
                fact_lines = [f"{f['source']} -[{f['relation']}]-> {f['target']}" for f in facts]
                context_parts.append(f"[Graph facts about '{entity}']\n" + "\n".join(fact_lines))

        print(f"  [retriever] pulled {len(chunks)} chunks + graph facts for {len(entities)} entities")

    return {"context": "\n\n---\n\n".join(context_parts)}


# --- Node 3: Reasoner ----------------------------------------------------

def reasoning_node(state: GraphRAGState) -> dict:
    prompt = f"""Answer the question using ONLY the context provided below.
If the context doesn't fully answer the question, say what's missing.

CONTEXT:
{state['context']}

QUESTION: {state['query']}

ANSWER:"""

    answer = call_llm(prompt, max_tokens=500)
    print(f"  [reasoner] generated answer ({len(answer)} chars)")
    return {"answer": answer}


# --- Node 4: Verifier ------------------------------------------------------

def verifier_node(state: GraphRAGState) -> dict:
    prompt = f"""You are fact-checking an answer against the source context it was based on.

CONTEXT:
{state['context']}

ANSWER TO CHECK:
{state['answer']}

In 1-2 sentences, state whether the answer is well-supported by the context,
or flag anything that seems unsupported or overstated."""

    verification = call_llm(prompt, max_tokens=150)
    print(f"  [verifier] done")
    return {"verification": verification}


# --- Build the graph -------------------------------------------------------

def build_pipeline():
    graph = StateGraph(GraphRAGState)
    graph.add_node("router", router_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("reasoner", reasoning_node)
    graph.add_node("verifier", verifier_node)

    graph.add_edge(START, "router")
    graph.add_edge("router", "retriever")
    graph.add_edge("retriever", "reasoner")
    graph.add_edge("reasoner", "verifier")
    graph.add_edge("verifier", END)

    return graph.compile()


def ask(query: str) -> GraphRAGState:
    pipeline = build_pipeline()
    result = pipeline.invoke({"query": query, "search_type": "", "context": "", "answer": "", "verification": ""})
    return result


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "What is retrieval-augmented generation?"
    print(f"\nQuery: {query}\n")
    result = ask(query)

    print(f"\n{'='*60}")
    print(f"ANSWER:\n{result['answer']}")
    print(f"\n{'='*60}")
    print(f"VERIFICATION:\n{result['verification']}")