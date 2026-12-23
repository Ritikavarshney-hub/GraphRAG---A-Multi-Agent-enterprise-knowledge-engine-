"""
STEP 3a: Use an LLM to extract entities + relationships from each chunk.

Uses the Groq API (free tier, no billing setup required, fast inference,
high rate limits) to run an open-source model (Llama 3.3 70B) for
extraction — avoids the credit/quota issues of paid or gated free tiers.
"""

import json
import re
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import settings

client = Groq(api_key=settings.groq_api_key)
MODEL_NAME = "llama-3.3-70b-versatile"

EXTRACTION_PROMPT = """You are an information extraction engine for building a knowledge graph.

Read the text below and extract:
1. ENTITIES — important people, organizations, technologies, concepts, or products.
2. RELATIONSHIPS — how those entities connect to each other, as (source, relation, target) triples.

Rules:
- Entity "type" must be one of: Person, Organization, Technology, Concept, Product, Location, Event, Other
- Relation labels should be short verb phrases in UPPER_SNAKE_CASE, e.g. WORKS_AT, DEVELOPED_BY, USES, PART_OF, COMPETES_WITH
- Only extract what is explicitly stated or clearly implied in the text — do not invent facts.
- Respond with ONLY valid JSON, no preamble, no markdown code fences, no explanation.

JSON schema:
{{
  "entities": [{{"name": "string", "type": "string"}}],
  "relationships": [{{"source": "string", "relation": "string", "target": "string"}}]
}}

TEXT:
{chunk_text}
"""


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=3, max=30), reraise=True)
def extract_from_chunk(chunk_text: str) -> dict:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=2000,
        messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(chunk_text=chunk_text)}],
    )
    raw_text = response.choices[0].message.content
    cleaned = _strip_json_fences(raw_text)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        print("  [warn] failed to parse JSON, skipping this chunk")
        return {"entities": [], "relationships": []}

    data.setdefault("entities", [])
    data.setdefault("relationships", [])

    data["entities"] = [e for e in data["entities"] if isinstance(e, dict) and "name" in e]
    data["relationships"] = [
        r for r in data["relationships"]
        if isinstance(r, dict) and "source" in r and "target" in r and "relation" in r
    ]

    return data


if __name__ == "__main__":
    sample = "Anthropic was founded in 2021 by former OpenAI researchers. It develops the Claude family of large language models."
    result = extract_from_chunk(sample)
    print(json.dumps(result, indent=2))