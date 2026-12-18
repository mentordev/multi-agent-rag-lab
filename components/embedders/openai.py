"""OpenAI embedder adapter for Multi-Agent RAG Lab.

Implements the Embedder protocol from components/interfaces.py.
Uses openai Python package for embeddings via text-embedding-3-small.
"""

import os
import sys

import openai

from components.interfaces import Embedder


class OpenAIEmbedder(Embedder):
    """OpenAI embeddings adapter.

    Uses the OpenAI API to generate embeddings for documents and queries.
    Default model: text-embedding-3-small
    """

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None, base_url: str | None = None):
        """Initialize the OpenAI embedder.

        Args:
            model: Embedding model name (default: text-embedding-3-small)
            api_key: API key. If None, reads from OPENAI_API_KEY env var.
            base_url: Optional API base URL (for OpenAI-compatible endpoints).
        """
        self.model = model
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if resolved_key is None and not base_url:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        client_kwargs = {}
        if resolved_key:
            client_kwargs["api_key"] = resolved_key
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = openai.OpenAI(**client_kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        texts = [t or "" for t in texts]
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [data.embedding for data in resp.data]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text.

        Args:
            text: Query text to embed

        Returns:
            Embedding vector
        """
        resp = self.client.embeddings.create(model=self.model, input=[text])
        return resp.data[0].embedding