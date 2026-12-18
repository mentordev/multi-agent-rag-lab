"""Shared offline fakes for smoke tests (no paid API calls)."""

import hashlib
import re

import pytest


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder."""

    def __init__(self, dim: int = 32):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", (text or "").lower()):
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            vec[int(digest, 16) % self.dim] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLM:
    """Echoes the retrieved context back as the answer."""

    def complete(self, prompt: str) -> str:
        return prompt.split("Question:")[0].replace("Context:", "").strip()


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def fake_llm():
    return FakeLLM()
