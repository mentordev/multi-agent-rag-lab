"""Qdrant vector store adapter (Phase 2).

Uses qdrant-client local persistent mode (path on disk, no server
required). Point it at a server URL later by replacing the client path.
"""

import uuid

from components.interfaces import VectorStore


class QdrantVectorStore(VectorStore):
    def __init__(self, collection_name: str = "rag", persist_path: str | None = None):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(path=persist_path or "./storage/qdrant")
        self.collection_name = collection_name

    def _ensure_collection(self, dim: int):
        from qdrant_client import models

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        from qdrant_client import models

        if not chunks:
            return
        self._ensure_collection(len(vectors[0]))
        points = [
            models.PointStruct(
                id=uuid.uuid4().hex,
                vector=vector,
                payload={
                    "text": chunk.get("text", ""),
                    "metadata": chunk.get("metadata", {}),
                    "source": chunk.get("metadata", {}).get("source", ""),
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, vector: list[float], k: int) -> list[dict]:
        if not self.client.collection_exists(self.collection_name):
            return []
        if hasattr(self.client, "query_points"):
            points = self.client.query_points(
                collection_name=self.collection_name, query=vector, limit=k,
            ).points
        else:
            points = self.client.search(
                collection_name=self.collection_name, query_vector=vector, limit=k,
            )
        return [
            {
                "text": point.payload.get("text", ""),
                "metadata": point.payload.get("metadata", {}),
                "distance": point.score,
            }
            for point in points
        ]

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            close()

    def delete(self, source: str) -> None:
        from qdrant_client import models

        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
                )
            ),
        )
