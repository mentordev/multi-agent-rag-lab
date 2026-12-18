"""Test openai-langchain-chroma profile."""
import os
import sys

sys.path.insert(0, os.getcwd())

import pytest

from lab.registry import check_profile, resolve_config


class TestOpenAILangChainChromaProfile:
    """Tests for openai-langchain-chroma profile."""

    def test_profile_validates(self):
        """Profile should validate when OPENAI_API_KEY is set."""
        os.environ["OPENAI_API_KEY"] = "sk-test123456789abcdefghi"
        is_valid, config, missing = check_profile("openai-langchain-chroma")
        assert is_valid is True, f"Profile should be valid, got missing: {missing}"
        assert config.get("documents", {}).get("path") == "documents"
        assert config.get("documents", {}).get("recursive") is True
        assert ".pdf" in config.get("documents", {}).get("types", [])
        assert ".txt" in config.get("documents", {}).get("types", [])
        assert ".md" in config.get("documents", {}).get("types", [])
        assert ".docx" in config.get("documents", {}).get("types", [])

    def test_profile_resolves_config(self):
        """Config should resolve correct settings."""
        config = resolve_config(".", "openai-langchain-chroma")
        assert config["documents"]["path"] == "documents"
        assert config["documents"]["recursive"] is True
        assert config["chunking"]["chunk_size"] == 800
        assert config["chunking"]["chunk_overlap"] == 120

    def test_profile_missing_api_key(self):
        """Profile should fail validation without OPENAI_API_KEY."""
        if "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]
        is_valid, config, missing = check_profile("openai-langchain-chroma")
        assert is_valid is False
        assert any("OPENAI_API_KEY" in m for m in missing)


def test_smoke_ingest_and_answer(tmp_path, fake_embedder, fake_llm):
    """Offline smoke: ingest, incremental no-op, modify, then answer."""
    import json
    from pathlib import Path

    from components.orchestrators.plain_python import PlainPythonOrchestrator
    from components.retrievers.langchain import LangChainRetriever
    from components.stores.chroma import ChromaVectorStore
    from lab.registry import ingest_profile

    prof_dir = tmp_path / "profiles"
    prof_dir.mkdir()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "sample.txt").write_text(
        "Retrieval-augmented generation combines retrieval over documents "
        "with a language model to answer questions.",
        encoding="utf-8",
    )
    (prof_dir / "openai-langchain-chroma.yaml").write_text(
        "documents:\n  path: docs\n  types: [.txt]\n"
        "chunking:\n  chunk_size: 800\n  chunk_overlap: 120\n"
        "storage:\n  root: storage\n"
        "components:\n  embedder: openai\n  llm: openai\n  vector_store: chroma\n"
        "  retriever: langchain\n  orchestrator: plain_python\n",
        encoding="utf-8",
    )
    store = ChromaVectorStore(collection_name="smoke", persist_path=str(tmp_path / "storage"))
    components = {"embedder": fake_embedder, "vector_store": store}

    report = ingest_profile("openai-langchain-chroma", tmp_path, profiles_dir=prof_dir, components=components)
    assert report["chunks"] >= 1
    assert len(report["processed"]) == 1
    assert report["failed"] == []

    again = ingest_profile("openai-langchain-chroma", tmp_path, profiles_dir=prof_dir, components=components)
    assert again["chunks"] == 0
    assert len(again["unchanged"]) == 1

    (docs / "sample.txt").write_text(
        "Retrieval-augmented generation grounds answers in retrieved documents.",
        encoding="utf-8",
    )
    changed = ingest_profile("openai-langchain-chroma", tmp_path, profiles_dir=prof_dir, components=components)
    assert changed["chunks"] >= 1
    assert len(changed["processed"]) == 1

    first = json.loads(Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    retriever = LangChainRetriever(store, llm=fake_llm, embedder=fake_embedder)
    result = PlainPythonOrchestrator(retriever, fake_llm).ask(first["question"])
    assert "retrieval-augmented" in result["answer"].lower()
    assert result["sources"][0]["metadata"]["source"].endswith(first["expected_source"])