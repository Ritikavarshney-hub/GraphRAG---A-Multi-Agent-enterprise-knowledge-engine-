"""
STEP 3c: Orchestrate the full graph-building pipeline.

Reads data/processed/chunks.jsonl (produced by chunk_documents.py),
runs each chunk through LLM extraction (Llama 3.3 70B via Groq), and writes the result into a
local NetworkX graph (saved to data/processed/knowledge_graph.graphml).

RESILIENCE NOTES (important for slow/unstable networks):
- Progress is saved to disk every CHECKPOINT_EVERY chunks, not just at
  the very end. If the script crashes or you Ctrl+C it, you don't lose
  everything that ran before the crash.
- A "processed chunk ids" log is kept so you can re-run this script and
  it will SKIP chunks it already succeeded on, only working through the
  remaining ones. This makes it safe to just re-run after a timeout.
- If a single chunk fails after all retries, it's logged and skipped —
  it no longer kills the entire run.

Run:
    python -m src.graph.build_graph
"""

import json
from pathlib import Path
from tqdm import tqdm

from src.graph.extract_entities import extract_from_chunk
from src.graph.networkx_store import LocalGraphStore, GRAPH_PATH

CHUNKS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "chunks.jsonl"
PROCESSED_LOG_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "processed_chunk_ids.txt"

CHECKPOINT_EVERY = 10  # save the graph to disk every N successfully processed chunks


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"{CHUNKS_PATH} not found. Run `python -m src.ingestion.chunk_documents` first."
        )
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_processed_ids() -> set[str]:
    if not PROCESSED_LOG_PATH.exists():
        return set()
    return set(PROCESSED_LOG_PATH.read_text(encoding="utf-8").splitlines())


def mark_processed(chunk_id: str):
    with PROCESSED_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(chunk_id + "\n")


def build_graph(clear_first: bool = False, resume: bool = True):
    chunks = load_chunks()
    store = LocalGraphStore()

    if clear_first and not resume:
        print("Clearing existing graph...")
        store.clear_all()
        if PROCESSED_LOG_PATH.exists():
            PROCESSED_LOG_PATH.unlink()
    else:
        store.load()  # pick up wherever the graph currently is

    already_done = load_processed_ids() if resume else set()
    remaining = [c for c in chunks if c["chunk_id"] not in already_done]

    if already_done:
        print(f"Resuming: {len(already_done)} chunks already processed, {len(remaining)} remaining.")
    else:
        print(f"Extracting entities/relationships from {len(remaining)} chunks...")

    failed = []
    processed_since_checkpoint = 0

    for chunk in tqdm(remaining):
        try:
            extraction = extract_from_chunk(chunk["text"])
            store.write_extraction(
                chunk_id=chunk["chunk_id"],
                source_doc=chunk["source_doc"],
                extraction=extraction,
            )
            mark_processed(chunk["chunk_id"])
            processed_since_checkpoint += 1
        except Exception as e:
            # Don't let one bad chunk (timeout, malformed response, etc.)
            # kill the whole run — log it and move on.
            failed.append((chunk["chunk_id"], str(e)))
            tqdm.write(f"  [failed] {chunk['chunk_id']}: {e}")
            continue

        if processed_since_checkpoint >= CHECKPOINT_EVERY:
            store.save()
            processed_since_checkpoint = 0

    store.save()  # final save

    stats = store.stats()
    print(f"\nGraph build complete: {stats['nodes']} entities, {stats['relationships']} relationships")
    print(f"Graph saved to: {GRAPH_PATH}")

    if failed:
        print(f"\n{len(failed)} chunk(s) failed after retries and were skipped:")
        for chunk_id, err in failed[:10]:
            print(f"  - {chunk_id}: {err}")
        print("Re-run this script to retry only the chunks that haven't succeeded yet.")

    store.close()


if __name__ == "__main__":
    build_graph(clear_first=True, resume=True)