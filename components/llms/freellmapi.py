"""FreeLLMAPI LLM adapter: local OpenAI-compatible aggregator endpoint.

Defaults to the desktop router at http://127.0.0.1:31415/v1 with the
unified key from FREELLMAPI_API_KEY. Model "auto" lets the router pick.
"""

import os

from components.llms.openai import OpenAILLM

DEFAULT_BASE_URL = "http://127.0.0.1:31415/v1"


class FreeLLMAPILLM(OpenAILLM):
    """Chat adapter routed through a local FreeLLMAPI instance."""

    def __init__(self, model: str = "auto", temperature: float = 0,
                 api_key: str | None = None, base_url: str | None = None):
        super().__init__(
            model=model,
            temperature=temperature,
            api_key=api_key or os.environ.get("FREELLMAPI_API_KEY"),
            base_url=base_url or os.environ.get("FREELLMAPI_BASE_URL") or DEFAULT_BASE_URL,
        )
