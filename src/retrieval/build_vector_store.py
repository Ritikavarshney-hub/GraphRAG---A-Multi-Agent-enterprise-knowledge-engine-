"""
STEP 5c: Orchestrate embedding + upserting all chunks into Qdrant.

Reads data/processed/chunks.jsonl (the same file used for graph
extraction), embeds every chunk locally, and pushes them into Qdrant
in batches. This runs entirely offline except for the final upload —
no LLM API calls, no rate limits.

Run:
    python -m src.retrieval.build_vector_store
"""

import json
from pathlib import Path
from tqdm import tqdm

from src.retrieval.embeddings import embed_texts
from src.retrieval.qdrant_store import VectorStore

CHUNKS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "chunks.jsonl"
BATCH_SIZE = 32


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"{CHUNKS_PATH} not found. Run `python -m src.ingestion.chunk_documents` first."
        )
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_vector_store(recreate: bool = True):
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    store = VectorStore()
    store.ensure_collection(recreate=recreate)

    print(f"Embedding and upserting in batches of {BATCH_SIZE}...")
    for i in tqdm(range(0, len(chunks), BATCH_SIZE)):
        batch = chunks[i:i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        vectors = embed_texts(texts)
        store.upsert_chunks(batch, vectors)

    total = store.count()
    print(f"\nVector store build complete: {total} chunks indexed in Qdrant.")


if __name__ == "__main__":
    build_vector_store(recreate=True)