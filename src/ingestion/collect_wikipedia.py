"""
STEP 1a: Collect raw data from Wikipedia.

NOTE: This talks to Wikipedia's Action API directly with `requests`
instead of using the `wikipedia` PyPI package. That package is old,
unmaintained, and breaks in two ways on modern setups:
  1. It hardcodes an http:// API URL that gets mishandled.
  2. It sends no User-Agent header — Wikimedia's servers now require
     a descriptive User-Agent identifying the client, and silently
     return a non-JSON error page without one, which crashes the
     package with a confusing JSONDecodeError.

Calling the API directly with a proper User-Agent avoids both issues.

Run this file directly to download a set of articles on a topic
and save them as plain-text files in data/raw/.

Usage:
    python -m src.ingestion.collect_wikipedia
"""

import requests
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
API_URL = "https://en.wikipedia.org/w/api.php"

# Wikimedia requires a descriptive User-Agent identifying the app/contact.
# See: https://meta.wikimedia.org/wiki/User-Agent_policy
HEADERS = {
    "User-Agent": "GraphRAG-Knowledge-Engine/1.0 (https://github.com/Ritikavarshney-hub/GraphRAG---A-Multi-Agent-enterprise-knowledge-engine-)"
}

# Change this list to whatever knowledge domain you want your graph to cover.
# Keep it to a coherent theme for your first run — it makes the graph
# much easier to reason about while you're learning.
TOPICS = [
    "Artificial intelligence",
    "Machine learning",
    "Retrieval-augmented generation",
    "Knowledge graph",
    "Neural network",
    "Large language model",
    "Natural language processing",
    "Anthropic (company)",
    "OpenAI",
    "Vector database",
]


def fetch_article(title: str) -> dict | None:
    """Fetch a single article's plain-text content via the Wikipedia Action API."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "explaintext": 1,
        "redirects": 1,
        "inprop": "url",
        "titles": title,
    }

    response = requests.get(API_URL, params=params, headers=HEADERS, timeout=15)
    response.raise_for_status()

    try:
        data = response.json()
    except ValueError:
        print(f"  [skip] non-JSON response for '{title}' (status {response.status_code})")
        return None

    pages = data.get("query", {}).get("pages", {})
    for page_id, page in pages.items():
        if page_id == "-1" or "missing" in page:
            return None
        return {
            "title": page.get("title", title),
            "url": page.get("fullurl", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"),
            "content": page.get("extract", ""),
        }
    return None


def collect(topics: list[str] = TOPICS) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for topic in topics:
        try:
            article = fetch_article(topic)
        except requests.RequestException as e:
            print(f"  [skip] network error fetching '{topic}': {e}")
            continue

        if not article or not article["content"]:
            print(f"  [skip] no content found for '{topic}'")
            continue

        safe_name = topic.lower().replace(" ", "_").replace("(", "").replace(")", "")
        out_path = RAW_DIR / f"{safe_name}.txt"
        out_path.write_text(
            f"TITLE: {article['title']}\nURL: {article['url']}\n\n{article['content']}",
            encoding="utf-8",
        )
        print(f"  [saved] {out_path.name}  ({len(article['content'])} chars)")


if __name__ == "__main__":
    print(f"Collecting {len(TOPICS)} Wikipedia articles into {RAW_DIR} ...")
    collect()
    print("Done.")