"""Guard: no literal API keys anywhere in the project sources.

Keys must come only from environment variables populated by `.env`.
Patterns match real-key shapes only; short fake dummy values used in
tests (for example `sk-test`) intentionally do not match. The scan
reports file names and pattern names only — never matched text.
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

PATTERNS = {
    "openai-proj": re.compile("sk-" + "proj-" + "[A-Za-z0-9_-]{20,}"),
    "openai-legacy": re.compile("sk-" + "[A-Za-z0-9]{32,}"),
    "freellmapi": re.compile("freellmapi-" + "[A-Za-z0-9_-]{24,}"),
}
SKIP_DIRS = {".venvs", "storage", ".git", ".pytest_cache", "__pycache__"}
EXTS = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".json"}


def test_no_hardcoded_secrets_in_project_sources():
    root = Path(__file__).resolve().parent.parent
    offenders = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.suffix.lower() not in EXTS:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for name, pattern in PATTERNS.items():
                if pattern.search(text):
                    offenders.append(f"{path.relative_to(root)} :: {name}")
    assert offenders == [], "Hard-coded secret-shaped strings found:\n" + "\n".join(offenders)
