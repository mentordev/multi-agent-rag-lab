"""Test openai-langchain-qdrant profile (Phase 2)."""
import os
import sys

sys.path.insert(0, os.getcwd())

from lab.registry import check_profile, resolve_config


def test_profile_validates():
    os.environ["OPENAI_API_KEY"] = "sk-test123456789abcdefghi"
    is_valid, config, missing = check_profile("openai-langchain-qdrant")
    assert is_valid is True, f"Profile should be valid, got missing: {missing}"


def test_profile_resolves_config():
    config = resolve_config(".", "openai-langchain-qdrant")
    assert config["components"]["retriever"] == "langchain"
    assert config["components"]["vector_store"] == "qdrant"
    assert ".xlsx" in config["documents"]["types"]
    assert config["documents"]["image_mode"] == "skip"


def test_smoke_ingest_and_answer(tmp_path, fake_embedder, fake_llm):
    """Offline smoke: ingest into Qdrant local, retrieve via LangChain adapter, answer."""
    import json
    from pathlib import Path

    from components.orchestrators.plain_python import PlainPythonOrchestrator
    from components.retrievers.langchain import LangChainRetriever
    from components.stores.qdrant import QdrantVectorStore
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
    (prof_dir / "openai-langchain-qdrant.yaml").write_text(
        "documents:\n  path: docs\n  types: [.txt]\n"
        "chunking:\n  chunk_size: 800\n  chunk_overlap: 120\n"
        "storage:\n  root: storage\n"
        "components:\n  embedder: openai\n  llm: openai\n  vector_store: qdrant\n"
        "  retriever: langchain\n  orchestrator: plain_python\n",
        encoding="utf-8",
    )
    store = QdrantVectorStore(collection_name="smoke", persist_path=str(tmp_path / "storage" / "qdrant"))
    components = {"embedder": fake_embedder, "vector_store": store}

    report = ingest_profile("openai-langchain-qdrant", tmp_path, profiles_dir=prof_dir, components=components)
    assert report["chunks"] >= 1
    assert report["failed"] == []

    again = ingest_profile("openai-langchain-qdrant", tmp_path, profiles_dir=prof_dir, components=components)
    assert again["chunks"] == 0

    first = json.loads(Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    retriever = LangChainRetriever(store, llm=fake_llm, embedder=fake_embedder)
    result = PlainPythonOrchestrator(retriever, fake_llm).ask(first["question"])
    assert "retrieval-augmented" in result["answer"].lower()
    assert result["sources"][0]["metadata"]["source"].endswith(first["expected_source"])
