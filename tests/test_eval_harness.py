"""Phase 3 evaluation harness tests (offline fakes, no paid calls)."""
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import pytest

_spec = importlib.util.spec_from_file_location("run_eval", Path("eval") / "run_eval.py")
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)


def _project(tmp_path, llm_provider="freellmapi", embedder_provider="freellmapi",
             vector_store="chroma", required_env="FREELLMAPI_API_KEY"):
    prof_dir = tmp_path / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "sample.txt").write_text(
        "Retrieval-augmented generation combines retrieval over documents "
        "with a language model to answer questions.",
        encoding="utf-8",
    )
    (prof_dir / "demo.yaml").write_text(
        "name: demo\n"
        "documents:\n  path: docs\n  types: [.txt]\n"
        "chunking:\n  chunk_size: 800\n  chunk_overlap: 120\n"
        "storage:\n  root: storage\n"
        f"requires:\n  env: [{required_env}]\n"
        "components:\n"
        f"  embedder: {{provider: {embedder_provider}, model: auto}}\n"
        f"  llm: {{provider: {llm_provider}, model: auto}}\n"
        f"  vector_store: {vector_store}\n"
        "  retriever: langchain\n"
        "  orchestrator: plain_python\n"
        "install:\n  pip: ['python-dotenv==1.2.4']\n",
        encoding="utf-8",
    )
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "questions.jsonl").write_text(
        json.dumps({"question": "What is retrieval-augmented generation?",
                    "expected_source": "sample.txt",
                    "expected_answer_contains": ["retrieval-augmented"]}) + "\n"
        + json.dumps({"question": "What is missing?",
                      "expected_source": "missing.txt"}) + "\n",
        encoding="utf-8",
    )
    return prof_dir


def _factory(tmp_path, fake_embedder, fake_llm):
    from components.orchestrators.plain_python import PlainPythonOrchestrator
    from components.retrievers.langchain import LangChainRetriever
    from components.stores.chroma import ChromaVectorStore

    def make(profile_name, config, storage_root):
        store = ChromaVectorStore(collection_name="eval", persist_path=str(tmp_path / "store"))
        retriever = LangChainRetriever(store, llm=fake_llm, embedder=fake_embedder)
        return {
            "embedder": fake_embedder,
            "vector_store": store,
            "llm": fake_llm,
            "retriever": retriever,
            "orchestrator": PlainPythonOrchestrator(retriever, fake_llm),
        }

    return make


def test_evaluation_hit_correctness_and_results_file(tmp_path, monkeypatch, fake_embedder, fake_llm):
    _project(tmp_path)
    monkeypatch.setenv("FREELLMAPI_API_KEY", "freellmapi-test")

    summary = run_eval.run_evaluation(
        ["demo"], project_root=tmp_path,
        components_factory=_factory(tmp_path, fake_embedder, fake_llm),
    )

    assert summary["skipped"] == []
    result = summary["results"][0]
    assert result["metrics"]["hit_rate"] == 0.5
    assert result["metrics"]["correctness_rate"] == 1.0
    assert result["metrics"]["ingestion_failures"] == 0
    assert result["ingest"]["chunks"] >= 1

    saved = json.loads((tmp_path / "eval" / "results" / "demo_800_120.json").read_text(encoding="utf-8"))
    assert saved["chunk_size"] == 800
    assert saved["metrics"]["hit_rate"] == 0.5


def test_paid_profile_requires_confirmation(tmp_path, monkeypatch, fake_embedder, fake_llm):
    _project(tmp_path, llm_provider="openai", embedder_provider="openai", required_env="OPENAI_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    with pytest.raises(run_eval.ConfirmationRequired):
        run_eval.run_evaluation(
            ["demo"], project_root=tmp_path,
            components_factory=_factory(tmp_path, fake_embedder, fake_llm),
            assume_confirmed=False,
        )

    assert not (tmp_path / "eval" / "results").exists()


def test_pgvector_without_dsn_skipped(tmp_path, monkeypatch):
    _project(tmp_path, vector_store="pgvector")
    monkeypatch.setenv("FREELLMAPI_API_KEY", "freellmapi-test")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("PGVECTOR_DSN", raising=False)

    def boom(*args, **kwargs):
        raise AssertionError("factory must not be called for skipped profile")

    summary = run_eval.run_evaluation(
        ["demo"], project_root=tmp_path, components_factory=boom,
    )

    assert summary["results"] == []
    assert any("pgvector requires" in r for r in summary["skipped"][0]["reasons"])


def test_estimate_cost_free_vs_paid():
    questions = [{"question": "hello world"}]
    free = run_eval.estimate_cost(
        {"components": {"llm": {"provider": "freellmapi", "model": "auto"},
                        "embedder": {"provider": "freellmapi", "model": "auto"}}},
        questions,
    )
    assert free["paid"] is False
    assert free["estimated_cost_usd"] == 0.0

    paid = run_eval.estimate_cost(
        {"components": {"llm": {"provider": "openai", "model": "gpt-4o-mini"},
                        "embedder": {"provider": "openai", "model": "text-embedding-3-small"}}},
        questions,
    )
    assert paid["paid"] is True
    assert paid["estimated_cost_usd"] > 0
