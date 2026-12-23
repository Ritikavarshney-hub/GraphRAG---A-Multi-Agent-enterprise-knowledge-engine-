"""
STEP 4a: Detect communities (clusters of related entities) in the graph.

Uses the Louvain algorithm to partition the knowledge graph into
communities — groups of entities that are more densely connected to
each other than to the rest of the graph.
"""

import json
from pathlib import Path
import networkx as nx
import community as community_louvain  # from the python-louvain package

GRAPH_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "knowledge_graph.graphml"
COMMUNITIES_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "communities.json"

MIN_COMMUNITY_SIZE = 3


def build_undirected_weighted_graph(multidigraph: nx.MultiDiGraph) -> nx.Graph:
    undirected = nx.Graph()
    undirected.add_nodes_from(multidigraph.nodes(data=True))

    for u, v, data in multidigraph.edges(data=True):
        if undirected.has_edge(u, v):
            undirected[u][v]["weight"] += 1
        else:
            undirected.add_edge(u, v, weight=1)

    return undirected


def detect_communities() -> dict[int, list[str]]:
    if not GRAPH_PATH.exists():
        raise FileNotFoundError(f"{GRAPH_PATH} not found. Run `python -m src.graph.build_graph` first.")

    print(f"Loading graph from {GRAPH_PATH} ...")
    multidigraph = nx.read_graphml(GRAPH_PATH)
    print(f"  {multidigraph.number_of_nodes()} entities, {multidigraph.number_of_edges()} relationships")

    undirected = build_undirected_weighted_graph(multidigraph)

    print("Running Louvain community detection...")
    partition = community_louvain.best_partition(undirected, weight="weight", random_state=42)

    communities: dict[int, list[str]] = {}
    for node, community_id in partition.items():
        communities.setdefault(community_id, []).append(node)

    communities = {
        cid: members for cid, members in communities.items()
        if len(members) >= MIN_COMMUNITY_SIZE
    }
    sorted_communities = sorted(communities.values(), key=len, reverse=True)
    final = {i: members for i, members in enumerate(sorted_communities)}

    COMMUNITIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with COMMUNITIES_PATH.open("w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    print(f"\nFound {len(final)} communities (size >= {MIN_COMMUNITY_SIZE}):")
    for cid, members in list(final.items())[:10]:
        preview = ", ".join(members[:6])
        more = f" (+{len(members) - 6} more)" if len(members) > 6 else ""
        print(f"  Community {cid} ({len(members)} entities): {preview}{more}")

    print(f"\nSaved to: {COMMUNITIES_PATH}")
    return final


if __name__ == "__main__":
    detect_communities()