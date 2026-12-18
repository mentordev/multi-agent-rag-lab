"""Ingest state: file hashing and incremental-ingest diffing (Phase 1)."""

import hashlib
import json
from pathlib import Path


def hash_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            h.update(block)
    return h.hexdigest()


def load_state(state_path) -> dict:
    path = Path(state_path)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(state_path, state: dict) -> None:
    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def load_ingest_state(state_path):
    """Return (files, chunk_meta). Accepts legacy flat {source: hash} files."""
    data = load_state(state_path)
    if isinstance(data.get("files"), dict):
        meta = data.get("chunking") if isinstance(data.get("chunking"), dict) else {}
        return data["files"], meta
    return data, {}


def save_ingest_state(state_path, files: dict, chunk_meta: dict) -> None:
    save_state(state_path, {"files": files, "chunking": chunk_meta})


def diff_sources(current: dict, state: dict, rebuild: bool = False):
    """Return (changed, unchanged, deleted) source lists."""
    deleted = [s for s in state if s not in current]
    if rebuild:
        return list(current), [], deleted
    changed = [s for s, h in current.items() if state.get(s) != h]
    unchanged = [s for s, h in current.items() if state.get(s) == h]
    return changed, unchanged, deleted
