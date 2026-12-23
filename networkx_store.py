"""
STEP 3b (LOCAL VERSION): Store extracted entities/relationships using NetworkX.

This replaces Neo4j — no account, no credentials, no cloud dependency.
The graph lives in memory while the script runs, and gets saved to a
local file (data/processed/knowledge_graph.graphml) so you can reload
it later or open it in visualization tools like Gephi.

Design notes (same as the Neo4j version):
- We use a MultiDiGraph so the same two entities can have multiple
  distinct relationship types between them (e.g. "Claude" -[DEVELOPED_BY]-> "Anthropic"
  AND "Claude" -[COMPETES_WITH]-> "GPT-4").
- Adding a node that already exists just updates its attributes —
  this is what makes "Claude" mentioned in 10 chunks become ONE node,
  not 10 duplicates.
- Every edge stores `source_chunk` and `source_doc` so later you can
  trace any claim back to the exact text it came from — this is what
  your Verifier Agent will use to fact-check answers.
"""

import json
from pathlib import Path
import networkx as nx

GRAPH_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "knowledge_graph.graphml"


class LocalGraphStore:
    def __init__(self):
        self.graph = nx.MultiDiGraph()

    def clear_all(self):
        self.graph.clear()

    def write_extraction(self, chunk_id: str, source_doc: str, extraction: dict):
        entities = extraction.get("entities", [])
        relationships = extraction.get("relationships", [])

        for ent in entities:
            name = ent["name"]
            ent_type = ent.get("type", "Other")
            if self.graph.has_node(name):
                # Node already exists (mentioned in an earlier chunk) — keep its type.
                continue
            self.graph.add_node(name, type=ent_type)

        for rel in relationships:
            source = rel["source"]
            target = rel["target"]
            relation = rel.get("relation", "RELATED_TO")

            # Make sure both endpoints exist as nodes even if the extractor
            # didn't list them separately in "entities".
            if not self.graph.has_node(source):
                self.graph.add_node(source, type="Other")
            if not self.graph.has_node(target):
                self.graph.add_node(target, type="Other")

            self.graph.add_edge(
                source,
                target,
                relation=relation,
                source_chunk=chunk_id,
                source_doc=source_doc,
            )

    def save(self):
        GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(self.graph, GRAPH_PATH)

    def load(self):
        if GRAPH_PATH.exists():
            self.graph = nx.read_graphml(GRAPH_PATH)

    def stats(self) -> dict:
        return {
            "nodes": self.graph.number_of_nodes(),
            "relationships": self.graph.number_of_edges(),
        }

    def close(self):
        # No connection to close for a local graph — kept for interface
        # compatibility with the Neo4j version.
        self.save()
