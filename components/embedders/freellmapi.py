"""FreeLLMAPI embedder adapter: local OpenAI-compatible aggregator endpoint.

Defaults to the desktop router at http://127.0.0.1:31415/v1 with the
unified key from FREELLMAPI_API_KEY. Model "auto" lets the router pick
an embedding model from the active chain.
"""

import os

from components.embedders.openai import OpenAIEmbedder
from components.llms.freellmapi import DEFAULT_BASE_URL


class FreeLLMAPIEmbedder(OpenAIEmbedder):
    """Embeddings adapter routed through a local FreeLLMAPI instance."""

    def __init__(self, model: str = "auto", api_key: str | None = None, base_url: str | None = None):
        super().__init__(
            model=model,
            api_key=api_key or os.environ.get("FREELLMAPI_API_KEY"),
            base_url=base_url or os.environ.get("FREELLMAPI_BASE_URL") or DEFAULT_BASE_URL,
        )
