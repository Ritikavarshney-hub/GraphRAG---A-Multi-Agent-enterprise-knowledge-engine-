"""
Quick manual test: run a query against the vector store.
"""

import sys
from src.retrieval.embeddings import embed_text
from src.retrieval.qdrant_store import VectorStore


def search(query: str, top_k: int = 5):
    store = VectorStore()
    query_vector = embed_text(query)
    results = store.search(query_vector, top_k=top_k)

    print(f"\nQuery: {query}\n")
    for i, r in enumerate(results, 1):
        print(f"{i}. [score={r['score']:.3f}] ({r['source_doc']})")
        print(f"   {r['text'][:200]}...")
        print()


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "What is retrieval-augmented generation?"
    search(query)