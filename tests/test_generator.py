"""Generator + pin enforcer tests (mocked package index, offline)."""
import os
import sys
import urllib.error
import urllib.parse

sys.path.insert(0, os.getcwd())

import pytest
import yaml

from lab import generator, installer
from lab.registry import check_profile

PROFILE_YAML = """name: demo
description: demo profile
documents:
  path: docs
  types: [.txt, .pdf, .docx]
chunking:
  chunk_size: 800
  chunk_overlap: 120
storage:
  root: storage
requires:
  python: "3.14"
  env: [OPENAI_API_KEY]
components:
  embedder: openai
  llm: openai
  vector_store: chroma
  retriever: langchain
  orchestrator: plain_python
install:
  packages: [django]
"""

VERSIONS = {"openai": "1.0.0", "pypdf": "2.0.0", "python-dotenv": "4.0.0"}


def _fake_fetcher(fail_package=None, missing_os=None):
    def fetch(url):
        pkg = urllib.parse.unquote(url.rstrip("/").split("/")[-1])
        if pkg == fail_package:
            raise urllib.error.HTTPError(url, 404, "not found", None, None)
        version = VERSIONS.get(pkg, "1.0.0")
        dist = pkg.replace("-", "_")
        files = [
            {"filename": f"{dist}-{version}-cp314-cp314-win_amd64.whl"},
            {"filename": f"{dist}-{version}-cp314-cp314-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"},
        ]
        if missing_os != "macos":
            files.append({"filename": f"{dist}-{version}-cp314-cp314-macosx_10_9_universal2.whl"})
        return {"name": pkg, "versions": [version], "files": files}

    return fetch


def _project(tmp_path, yaml_text=PROFILE_YAML, name="demo"):
    prof_dir = tmp_path / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs").mkdir(exist_ok=True)
    path = prof_dir / f"{name}.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return prof_dir, path


def test_generate_writes_pins_and_preserves_fields(tmp_path):
    prof_dir, path = _project(tmp_path)

    result = generator.generate_profile(
        "demo", tmp_path, profiles_dir=prof_dir,
        index_url="https://pypi.org/simple", fetcher=_fake_fetcher(), cache={},
    )

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["name"] == "demo"
    assert set(data["install"].keys()) == {"pip"}
    assert all(generator.is_pinned(p) for p in data["install"]["pip"])
    assert "openai==1.0.0" in data["install"]["pip"]
    assert "pypdf==2.0.0" in data["install"]["pip"]
    assert "python-dotenv==4.0.0" in data["install"]["pip"]
    assert result["package_index"] == "https://pypi.org/simple"


def test_generate_missing_wheel_aborts_without_writing(tmp_path):
    _, path = _project(tmp_path)
    before = path.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="no Python 3.14 wheel for macos"):
        generator.generate_profile(
            "demo", tmp_path, profiles_dir=tmp_path / "profiles",
            fetcher=_fake_fetcher(missing_os="macos"), cache={},
        )

    assert path.read_text(encoding="utf-8") == before


def test_generate_missing_package_aborts_without_writing(tmp_path):
    _, path = _project(tmp_path)
    before = path.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="not found on configured index"):
        generator.generate_profile(
            "demo", tmp_path, profiles_dir=tmp_path / "profiles",
            fetcher=_fake_fetcher(fail_package="openai"), cache={},
        )

    assert path.read_text(encoding="utf-8") == before


def test_check_enforcer_unpinned_and_shared_conflict(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    base = """name: {name}
documents:
  path: docs
  types: [.txt]
requires:
  env: [OPENAI_API_KEY]
install:
  pip: {pins}
"""
    prof_dir, _ = _project(tmp_path, base.format(name="a", pins='["python-dotenv==1.0.0", "openai"]'), name="a")
    (prof_dir / "b.yaml").write_text(
        base.format(name="b", pins='["python-dotenv==2.0.0"]'), encoding="utf-8"
    )

    is_valid, _, missing = check_profile("a", tmp_path, profiles_dir=prof_dir)

    assert is_valid is False
    assert any("Unpinned install.pip" in m for m in missing)
    assert any("Shared package pin mismatch for python-dotenv" in m for m in missing)


def test_install_refuses_without_generated_pins(tmp_path):
    _project(tmp_path)

    with pytest.raises(SystemExit) as exc_info:
        installer.install_profile("demo", tmp_path)

    assert exc_info.value.code == 1
    assert not (tmp_path / ".venvs" / "demo").exists()


def test_ingest_chunk_change_requires_rebuild(tmp_path, fake_embedder):
    from components.stores.chroma import ChromaVectorStore
    from lab.ingest_state import load_ingest_state
    from lab.registry import ingest_profile

    prof_dir, path = _project(tmp_path)
    (tmp_path / "docs" / "sample.txt").write_text(
        "Retrieval-augmented generation grounds answers in retrieved documents.",
        encoding="utf-8",
    )
    store = ChromaVectorStore(collection_name="smoke", persist_path=str(tmp_path / "storage"))
    components = {"embedder": fake_embedder, "vector_store": store}

    report = ingest_profile("demo", tmp_path, profiles_dir=prof_dir, components=components)
    assert report["chunks"] >= 1
    _, meta = load_ingest_state(tmp_path / "storage" / "demo" / "ingest_state.json")
    assert meta["chunk_size"] == 800

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["chunking"]["chunk_size"] = 400
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="Chunk settings changed"):
        ingest_profile("demo", tmp_path, profiles_dir=prof_dir, components=components)
