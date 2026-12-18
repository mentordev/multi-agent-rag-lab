"""LangChain retriever adapter for Multi-Agent RAG Lab.

Implements the Retriever protocol (via LLM protocol) using LangChain's
retriever interface integrated with Chroma vector store.
"""

from components.interfaces import Retriever, LLM, VectorStore


class LangChainRetriever(Retriever):
    """LangChain retriever adapter.

    Wraps a Chroma vector store with LangChain's retriever interface,
    using an LLM for question answering.
    """

    def __init__(self, vector_store: VectorStore, llm: LLM = None, embedder=None, search_k: int = 4):
        """Initialize the LangChain retriever.

        Args:
            vector_store: ChromaVectorStore instance
            llm: OpenAILLM or compatible adapter (kept for interface symmetry)
            embedder: Embedder for queries; OpenAIEmbedder created lazily if None
            search_k: Number of documents to retrieve
        """
        self.vector_store = vector_store
        self.llm = llm
        self.embedder = embedder
        self.search_k = search_k

    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        """Retrieve relevant documents for a question.

        Args:
            question: User's question
            k: Override default search_k (uses self.search_k if None)

        Returns:
            List of chunk dictionaries with 'text' and 'metadata' keys
        """
        k = k or self.search_k

        # Get query embedding
        embedder = self.embedder
        if embedder is None:
            from components.embedders.openai import OpenAIEmbedder
            embedder = OpenAIEmbedder()
        query_vector = embedder.embed_query(question)

        # Search vector store
        results = self.vector_store.search(query_vector, k)

        return results