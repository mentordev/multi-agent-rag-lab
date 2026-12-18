"""Test freellmapi-langchain-chroma profile."""
import os
import sys

sys.path.insert(0, os.getcwd())

from lab.registry import check_profile, resolve_config


def test_profile_validates():
    os.environ["FREELLMAPI_API_KEY"] = "freellmapi-test"
    is_valid, config, missing = check_profile("freellmapi-langchain-chroma")
    assert is_valid is True, f"Profile should be valid, got missing: {missing}"


def test_profile_resolves_config():
    config = resolve_config(".", "freellmapi-langchain-chroma")
    assert config["components"]["llm"]["provider"] == "freellmapi"
    assert config["components"]["llm"]["model"] == "auto"
    assert config["components"]["embedder"]["provider"] == "freellmapi"
    assert config["components"]["vector_store"] == "chroma"
    assert "FREELLMAPI_API_KEY" in config["requires"]["env"]
