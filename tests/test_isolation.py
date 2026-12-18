"""Test that profiles use isolated configurations."""
import os
import sys

sys.path.insert(0, os.getcwd())

from lab.registry import resolve_config, check_profile


def test_profiles_have_distinct_configs():
    """Each profile should resolve its own component settings."""
    config1 = resolve_config(".", "openai-langchain-chroma")
    config2 = resolve_config(".", "openai-llamaindex-chroma")

    # Both should have documents path
    assert config1["documents"]["path"] == "documents"
    assert config2["documents"]["path"] == "documents"

    # Both should have same chunk defaults
    assert config1["chunking"]["chunk_size"] == config2["chunking"]["chunk_size"] == 800
    assert config1["chunking"]["chunk_overlap"] == config2["chunking"]["chunk_overlap"] == 120

    # Both should require OPENAI_API_KEY
    is_valid1, _, _ = check_profile("openai-langchain-chroma")
    is_valid2, _, _ = check_profile("openai-llamaindex-chroma")
    assert is_valid1 is True  # With key set
    assert is_valid2 is True


def test_env_key_not_leaked_between_profiles():
    """Checking one profile should not affect the other."""
    # Set key, check both profiles
    os.environ["OPENAI_API_KEY"] = "sk-test123"
    valid1, _, _ = check_profile("openai-langchain-chroma")
    valid2, _, _ = check_profile("openai-llamaindex-chroma")
    assert valid1 is True
    assert valid2 is True

    # Remove key, both should fail
    del os.environ["OPENAI_API_KEY"]
    valid1, _, _ = check_profile("openai-langchain-chroma")
    valid2, _, _ = check_profile("openai-llamaindex-chroma")
    assert valid1 is False
    assert valid2 is False