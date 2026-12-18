"""Chroma vector store adapter for Multi-Agent RAG Lab.

Implements the VectorStore protocol from components/interfaces.py.
Uses chromadb Python package for vector storage and retrieval.
"""

import uuid

import chromadb
from components.interfaces import VectorStore


class ChromaVectorStore(VectorStore):
    """Chroma vector store adapter.

    Uses ChromaDB for vector storage and similarity search.
    Supports persistent storage with automatic collection management.
    """

    def __init__(self, collection_name: str = "rag", persist_path: str | None = None):
        """Initialize the Chroma vector store.

        Args:
            collection_name: Name of the Chroma collection
            persist_path: Path for persistent storage. If None, uses in-memory.
        """
        self.client = chromadb.PersistentClient(path=persist_path or "./storage")
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        """Add chunks and their vectors to the store.

        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
            vectors: List of embedding vectors corresponding to chunks
        """
        ids = [uuid.uuid4().hex for _ in chunks]
        metadatas = [chunk.get("metadata", {}) for chunk in chunks]
        documents = [chunk.get("text", "") for chunk in chunks]

        # Batch add to Chroma
        self.collection.add(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, vector: list[float], k: int) -> list[dict]:
        """Search for the k nearest vectors.

        Args:
            vector: Query embedding vector
            k: Number of results to return

        Returns:
            List of result dictionaries with 'text' and 'metadata' keys
        """
        results = self.collection.query(
            query_embeddings=[vector],
            n_results=k,
        )

        # Format results
        output = []
        if results["documents"] and len(results["documents"]) > 0:
            for i in range(len(results["documents"][0])):
                output.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] and results["metadatas"][0] else {},
                    "distance": results["distances"][0][i] if results["distances"] and results["distances"][0] else None,
                })
        return output

    def delete(self, source: str) -> None:
        """Delete chunks associated with a source file.

        Args:
            source: Source file path or identifier
        """
        # Delete by where condition filtering on source metadata
        self.collection.delete(where={"source": source})