"""Test openai-langchain-pgvector profile (Phase 2).

The adapter needs a reachable PostgreSQL + pgvector server. Without
RUN_PGVECTOR_TEST=1 the smoke test skips; config/check tests still run.
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import pytest

from lab.registry import check_profile, resolve_config


def test_profile_validates_with_dsn():
    os.environ["OPENAI_API_KEY"] = "sk-test123456789abcdefghi"
    os.environ["DATABASE_URL"] = "postgresql://user:pass@localhost:5432/rag"
    is_valid, config, missing = check_profile("openai-langchain-pgvector")
    assert is_valid is True, f"Profile should be valid, got missing: {missing}"


def test_profile_resolves_config():
    config = resolve_config(".", "openai-langchain-pgvector")
    assert config["components"]["vector_store"] == "pgvector"
    assert config["components"]["retriever"] == "langchain"
    assert "DATABASE_URL" in config["requires"]["env"]


def test_smoke_requires_server():
    if not os.environ.get("RUN_PGVECTOR_TEST"):
        pytest.skip("pgvector smoke requires PostgreSQL server and RUN_PGVECTOR_TEST=1")
    pytest.fail("Live pgvector smoke not implemented in offline suite")
