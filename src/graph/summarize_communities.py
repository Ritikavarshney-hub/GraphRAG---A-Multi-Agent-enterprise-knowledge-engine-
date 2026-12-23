"""
STEP 4b: Generate a natural-language summary for each community.
"""

import json
from pathlib import Path
import networkx as nx
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings

GRAPH_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "knowledge_graph.graphml"
COMMUNITIES_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "communities.json"
SUMMARIES_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "community_summaries.json"

client = Groq(api_key=settings.groq_api_key)
MODEL_NAME = "llama-3.3-70b-versatile"

SUMMARY_PROMPT = """You are summarizing one cluster of a knowledge graph for a
retrieval system. Below is a list of entities in this cluster and the
relationships that connect them.

Write a concise 2-4 sentence summary describing what this cluster of the
knowledge graph is about — the main theme and how the entities relate to
each other. Do not just list the entities; synthesize what they represent
together.

ENTITIES:
{entities}

RELATIONSHIPS:
{relationships}

Respond with ONLY the summary text, no preamble.
"""


def get_community_subgraph_facts(graph: nx.MultiDiGraph, members: list[str]) -> tuple[str, str]:
    member_set = set(members)
    relationship_lines = []

    for u, v, data in graph.edges(data=True):
        if u in member_set and v in member_set:
            relation = data.get("relation", "RELATED_TO")
            relationship_lines.append(f"{u} -[{relation}]-> {v}")

    entities_text = ", ".join(members)
    relationships_text = "\n".join(relationship_lines[:60]) or "(no direct relationships captured)"

    return entities_text, relationships_text


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=3, max=30), reraise=True)
def summarize_community(entities_text: str, relationships_text: str) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": SUMMARY_PROMPT.format(entities=entities_text, relationships=relationships_text),
        }],
    )
    return response.choices[0].message.content.strip()


def summarize_all_communities():
    if not COMMUNITIES_PATH.exists():
        raise FileNotFoundError(
            f"{COMMUNITIES_PATH} not found. Run `python -m src.graph.community_detection` first."
        )

    graph = nx.read_graphml(GRAPH_PATH)
    communities = json.loads(COMMUNITIES_PATH.read_text(encoding="utf-8"))

    summaries = {}
    if SUMMARIES_PATH.exists():
        summaries = json.loads(SUMMARIES_PATH.read_text(encoding="utf-8"))
        print(f"Resuming: {len(summaries)} community summaries already done.")

    print(f"Summarizing {len(communities)} communities...")
    for community_id, members in communities.items():
        if community_id in summaries:
            continue

        entities_text, relationships_text = get_community_subgraph_facts(graph, members)

        try:
            summary = summarize_community(entities_text, relationships_text)
        except Exception as e:
            print(f"  [failed] community {community_id}: {e}")
            continue

        summaries[community_id] = {
            "size": len(members),
            "members": members,
            "summary": summary,
        }
        print(f"  [done] community {community_id} ({len(members)} entities): {summary[:80]}...")

        SUMMARIES_PATH.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nAll community summaries saved to: {SUMMARIES_PATH}")


if __name__ == "__main__":
    summarize_all_communities()