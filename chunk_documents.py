"""
STEP 1b: Split raw documents into overlapping chunks.

Why chunking matters:
- An LLM extraction call works best on ~500-1000 words at a time
  (too big -> the model misses entities buried in the middle;
   too small -> you lose relationships that span sentences).
- We use a 100-word OVERLAP between consecutive chunks so an entity
  or relationship that sits right on a chunk boundary doesn't get lost.

Run directly:
    python -m src.ingestion.chunk_documents
"""

import json
from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

CHUNK_SIZE = 1000       # characters, roughly ~150-200 words
CHUNK_OVERLAP = 150     # characters of overlap between chunks


def chunk_all_documents() -> list[dict]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []
    txt_files = sorted(RAW_DIR.glob("*.txt"))

    if not txt_files:
        print(f"No .txt files found in {RAW_DIR}. Run collect_wikipedia.py first.")
        return []

    for file_path in txt_files:
        text = file_path.read_text(encoding="utf-8")
        chunks = splitter.split_text(text)

        for i, chunk_text in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{file_path.stem}_{i}",
                "source_doc": file_path.name,
                "chunk_index": i,
                "text": chunk_text,
            })

        print(f"  [chunked] {file_path.name} -> {len(chunks)} chunks")

    out_path = PROCESSED_DIR / "chunks.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(all_chunks)} total chunks to {out_path}")
    return all_chunks


if __name__ == "__main__":
    chunk_all_documents()
