"""
STEP 5b: Qdrant vector store wrapper.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from src.config import settings

COLLECTION_NAME = "graphrag_chunks"
VECTOR_SIZE = 384


class VectorStore:
    def __init__(self):
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    def ensure_collection(self, recreate: bool = False):
        exists = self.client.collection_exists(COLLECTION_NAME)
        if exists and recreate:
            self.client.delete_collection(COLLECTION_NAME)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
            )

    def upsert_chunks(self, chunks: list[dict], embeddings: list[list[float]]):
        points = []
        for chunk, vector in zip(chunks, embeddings):
            point_id = abs(hash(chunk["chunk_id"])) % (10**12)
            points.append(PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "source_doc": chunk["source_doc"],
                    "text": chunk["text"],
                },
            ))
        self.client.upsert(collection_name=COLLECTION_NAME, points=points)

    def search(self, query_vector: list[float], top_k: int = 5) -> list[dict]:
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
        ).points
        return [
            {
                "score": r.score,
                "chunk_id": r.payload["chunk_id"],
                "source_doc": r.payload["source_doc"],
                "text": r.payload["text"],
            }
            for r in results
        ]

    def count(self) -> int:
        info = self.client.get_collection(COLLECTION_NAME)
        return info.points_count