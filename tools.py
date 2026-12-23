"""
Shared retrieval tools used by the multi-agent pipeline.
"""

import json
from pathlib import Path
import networkx as nx
import numpy as np

from src.retrieval.embeddings import embed_text, embed_texts
from src.retrieval.qdrant_store import VectorStore

GRAPH_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "knowledge_graph.graphml"
SUMMARIES_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "community_summaries.json"

_graph = None
_community_summaries = None
_community_embeddings = None


def _load_graph() -> nx.MultiDiGraph:
    global _graph
    if _graph is None:
        _graph = nx.read_graphml(GRAPH_PATH)
    return _graph


def _load_communities():
    global _community_summaries, _community_embeddings
    if _community_summaries is None:
        _community_summaries = json.loads(SUMMARIES_PATH.read_text(encoding="utf-8"))
        texts = [c["summary"] for c in _community_summaries.values()]
        _community_embeddings = np.array(embed_texts(texts))
    return _community_summaries, _community_embeddings


def vector_search(query: str, top_k: int = 5) -> list[dict]:
    store = VectorStore()
    query_vector = embed_text(query)
    return store.search(query_vector, top_k=top_k)


def graph_neighbors(entity_name: str, max_neighbors: int = 10) -> list[dict]:
    graph = _load_graph()
    if entity_name not in graph:
        return []

    facts = []
    for _, target, data in list(graph.out_edges(entity_name, data=True))[:max_neighbors]:
        facts.append({"source": entity_name, "relation": data.get("relation", "RELATED_TO"), "target": target})
    for source, _, data in list(graph.in_edges(entity_name, data=True))[:max_neighbors]:
        facts.append({"source": source, "relation": data.get("relation", "RELATED_TO"), "target": entity_name})

    return facts


def find_matching_entities(text: str, max_matches: int = 5) -> list[str]:
    graph = _load_graph()
    text_lower = text.lower()
    matches = [node for node in graph.nodes if node.lower() in text_lower and len(node) > 3]
    matches.sort(key=len, reverse=True)
    return matches[:max_matches]


def global_search(query: str, top_k: int = 3) -> list[dict]:
    summaries, embeddings = _load_communities()
    query_vector = np.array(embed_text(query))

    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vector)
    scores = (embeddings @ query_vector) / np.where(norms == 0, 1e-9, norms)

    top_indices = np.argsort(scores)[::-1][:top_k]
    community_ids = list(summaries.keys())

    results = []
    for i in top_indices:
        cid = community_ids[i]
        info = summaries[cid]
        results.append({
            "community_id": cid,
            "score": float(scores[i]),
            "summary": info["summary"],
            "size": info["size"],
        })
    return results