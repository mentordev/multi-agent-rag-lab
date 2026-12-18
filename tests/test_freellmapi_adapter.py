"""FreeLLMAPI adapter tests (mocked OpenAI client, offline)."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())

import openai
import pytest

from components.embedders.freellmapi import FreeLLMAPIEmbedder
from components.llms.freellmapi import FreeLLMAPILLM


def _fake_client_class(captured):
    class FakeCompletions:
        def create(self, **kwargs):
            captured["chat"] = kwargs
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    class FakeEmbeddings:
        def create(self, **kwargs):
            captured["embed"] = kwargs
            return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])])

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())
            self.embeddings = FakeEmbeddings()

    return FakeClient


@pytest.fixture
def fake_openai(monkeypatch):
    captured = {}
    monkeypatch.setattr(openai, "OpenAI", _fake_client_class(captured))
    monkeypatch.setenv("FREELLMAPI_API_KEY", "unified-test-key")
    monkeypatch.delenv("FREELLMAPI_BASE_URL", raising=False)
    return captured


def test_freellmapi_llm_defaults(fake_openai):
    llm = FreeLLMAPILLM()
    assert llm.complete("hello") == "ok"
    assert fake_openai["client_kwargs"]["api_key"] == "unified-test-key"
    assert fake_openai["client_kwargs"]["base_url"] == "http://127.0.0.1:31415/v1"
    assert fake_openai["chat"]["model"] == "auto"


def test_freellmapi_embedder_defaults(fake_openai):
    embedder = FreeLLMAPIEmbedder()
    assert embedder.embed_query("hello") == [0.1, 0.2, 0.3]
    assert fake_openai["client_kwargs"]["api_key"] == "unified-test-key"
    assert fake_openai["client_kwargs"]["base_url"] == "http://127.0.0.1:31415/v1"
    assert fake_openai["embed"]["model"] == "auto"


def test_freellmapi_base_url_override(fake_openai, monkeypatch):
    monkeypatch.setenv("FREELLMAPI_BASE_URL", "http://127.0.0.1:9999/v1")
    FreeLLMAPILLM()
    assert fake_openai["client_kwargs"]["base_url"] == "http://127.0.0.1:9999/v1"


def test_registry_builds_freellmapi_provider(tmp_path, fake_openai):
    from lab.registry import build_rag

    prof_dir = tmp_path / "profiles"
    prof_dir.mkdir()
    (prof_dir / "freellmapi-langchain-chroma.yaml").write_text(
        "name: freellmapi-langchain-chroma\n"
        "documents:\n  path: docs\n  types: [.txt]\n"
        "storage:\n  root: storage\n"
        "components:\n"
        "  embedder: {provider: freellmapi, model: auto}\n"
        "  llm: {provider: freellmapi, model: auto}\n"
        "  vector_store: chroma\n"
        "  retriever: langchain\n"
        "  orchestrator: plain_python\n",
        encoding="utf-8",
    )

    rag = build_rag("freellmapi-langchain-chroma", tmp_path, profiles_dir=prof_dir)

    assert isinstance(rag["llm"], FreeLLMAPILLM)
    assert isinstance(rag["embedder"], FreeLLMAPIEmbedder)
    result = rag.ask("What is retrieval-augmented generation?")
    assert result["answer"] == "ok"
