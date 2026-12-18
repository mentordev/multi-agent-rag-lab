"""Haystack retriever adapter (Phase 2).

Implements the Retriever protocol over the shared VectorStore/Embedder
interfaces, mirroring the LangChain and LlamaIndex adapters.
"""

from components.interfaces import Embedder, Retriever, VectorStore


class HaystackRetriever(Retriever):
    """Retriever for Haystack-based profiles."""

    def __init__(self, vector_store: VectorStore, embedder: Embedder, search_k: int = 4):
        self.vector_store = vector_store
        self.embedder = embedder
        self.search_k = search_k

    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        k = k or self.search_k
        query_vector = self.embedder.embed_query(question)
        return self.vector_store.search(query_vector, k)
