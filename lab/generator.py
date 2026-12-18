"""Profile generator: pins install.pip from the configured package index.

Resolves each component-choice package to the current release on the
configured index (config `package_index`, default PyPI simple), requires
a CPython 3.14 wheel for Windows, Linux, and macOS, and writes
name==version pins into the profile. Fails closed: nothing is written
unless every package resolves. See PROJECT.md Section 4.4.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

DEFAULT_PACKAGE_INDEX = "https://pypi.org/simple"
PIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*(\[[^\]]+\])?==[^\s]+$")

_IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".tiff"}


def _provider(cfg, default):
    if isinstance(cfg, str):
        return cfg
    if isinstance(cfg, dict):
        return cfg.get("provider") or cfg.get("framework") or default
    return default


def _norm_types(types):
    return {
        (str(t).lower() if str(t).startswith(".") else f".{str(t).lower()}")
        for t in (types or [])
    }


def choices_to_packages(config: dict) -> list[str]:
    """Map resolved component choices + document types to package names."""
    components = config.get("components", {}) or {}
    packages = []

    def add(*names):
        for name in names:
            if name not in packages:
                packages.append(name)

    llm = _provider(components.get("llm", "openai"), "openai")
    if llm not in ("openai", "freellmapi"):
        raise ValueError(f"LLM provider '{llm}' not implemented")
    add("openai")

    embedder = _provider(components.get("embedder", "openai"), "openai")
    if embedder not in ("openai", "freellmapi"):
        raise ValueError(f"Embedder provider '{embedder}' not implemented")
    add("openai")

    vector_store = _provider(components.get("vector_store", "chroma"), "chroma")
    if vector_store == "chroma":
        add("chromadb")
    elif vector_store == "faiss":
        add("faiss-cpu")
    elif vector_store == "qdrant":
        add("qdrant-client")
    elif vector_store == "pgvector":
        add("psycopg[binary]", "pgvector")
    else:
        raise ValueError(f"Vector store provider '{vector_store}' not implemented")

    retriever = _provider(components.get("retriever", "langchain"), "langchain")
    if retriever == "langchain":
        add("langchain-openai", "langchain-chroma", "langchain-community", "langchain-text-splitters")
    elif retriever == "llamaindex":
        add("llama-index", "llama-index-vector-stores-chroma",
            "llama-index-embeddings-openai", "llama-index-llms-openai")
    elif retriever == "haystack":
        add("haystack-ai")
    else:
        raise ValueError(f"Retriever provider '{retriever}' not implemented")

    orchestrator = _provider(components.get("orchestrator", "plain_python"), "plain_python")
    if orchestrator != "plain_python":
        raise ValueError(f"Orchestrator provider '{orchestrator}' not implemented")

    types = _norm_types((config.get("documents", {}) or {}).get("types", []))
    if ".pdf" in types:
        add("pypdf")
    if ".docx" in types:
        add("python-docx")
    if types & {".html", ".htm"}:
        add("beautifulsoup4")
    if ".pptx" in types:
        add("python-pptx")
    if ".xlsx" in types:
        add("openpyxl")
    if types & _IMAGE_TYPES:
        add("pillow", "pytesseract")

    add("python-dotenv")
    return packages


def _fetch_json(url: str, fetcher=None) -> dict:
    if fetcher is not None:
        return fetcher(url)
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.pypi.simple.v1+json",
            "User-Agent": "labctl-generate/0.1",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _wheel_version(filename: str):
    if not filename.endswith(".whl"):
        return None
    parts = filename[:-4].split("-")
    if len(parts) < 5:
        return None
    return parts[1].replace("_", "-")


def _wheel_python_ok(filename: str) -> bool:
    parts = filename[:-4].split("-") if filename.endswith(".whl") else []
    if len(parts) < 5:
        return False
    python_tag, abi_tag = parts[-3], parts[-2]
    return python_tag in ("cp314", "py3", "py2.py3") or abi_tag == "abi3"


def _wheel_os_ok(filename: str, os_name: str) -> bool:
    if filename.endswith("-none-any.whl"):
        return True  # pure-Python wheel: runs on every OS
    if os_name == "windows":
        return filename.endswith("win_amd64.whl") or filename.endswith("win32.whl")
    if os_name == "linux":
        return ("manylinux" in filename or "musllinux" in filename) and (
            "x86_64" in filename or "aarch64" in filename
        )
    if os_name == "macos":
        return "macosx" in filename
    return False


def resolve_package(name: str, index_url: str, cache: dict, fetcher=None) -> str:
    """Resolve one package (extras allowed) to a pinned name==version."""
    if name in cache:
        return cache[name]
    base = name.split("[")[0]
    url = f"{index_url.rstrip('/')}/{urllib.parse.quote(base, safe='')}/"
    try:
        data = _fetch_json(url, fetcher)
    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"Package '{base}' not found on configured index {index_url} (HTTP {e.code})"
        ) from e
    except Exception as e:
        raise RuntimeError(f"Failed to fetch '{base}' from {index_url}: {e}") from e

    versions = data.get("versions") or []
    stable = [v for v in versions if not re.search(r"(a|b|c|rc|dev|pre)\d*$", str(v), re.I)]
    if not stable:
        raise RuntimeError(f"Package '{base}' has no stable release on {index_url}")
    latest = str(stable[-1])
    filenames = [f.get("filename", "") for f in (data.get("files") or [])]

    for os_name in ("windows", "linux", "macos"):
        ok = any(
            (_wheel_version(fn) or "").lower() == latest.lower()
            and _wheel_python_ok(fn)
            and _wheel_os_ok(fn, os_name)
            for fn in filenames
        )
        if not ok:
            raise RuntimeError(
                f"Package '{base}=={latest}' has no Python 3.14 wheel for {os_name} "
                f"on {index_url}; generation stopped (never downgraded)"
            )
    pin = f"{name}=={latest}"
    cache[name] = pin
    return pin


def generate_profile(profile_name: str, project_root: Path = Path("."),
                     profiles_dir: Path = Path("profiles"), index_url: str = None,
                     fetcher=None, cache: dict = None) -> dict:
    """Generate pinned install.pip for one profile. Writes nothing on failure."""
    from lab.registry import resolve_config

    project_root = Path(project_root)
    config = resolve_config(project_root, profile_name, profiles_dir)
    index = index_url or config.get("package_index") or DEFAULT_PACKAGE_INDEX

    profiles_path = Path(profiles_dir)
    if not profiles_path.is_absolute():
        profiles_path = project_root / profiles_path
    profile_path = profiles_path / f"{profile_name}.yaml"
    if not profile_path.exists():
        raise RuntimeError(f"Profile not found: {profile_path}")

    names = choices_to_packages(config)
    if cache is None:
        cache = {}
    pins = [resolve_package(name, index, cache, fetcher) for name in names]

    raw = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
    raw["install"] = {"pip": pins}
    profile_path.write_text(
        yaml.safe_dump(raw, sort_keys=False, default_flow_style=False, width=1000),
        encoding="utf-8",
    )
    return {
        "profile": profile_name,
        "pins": pins,
        "package_index": index,
        "path": str(profile_path),
    }


def is_pinned(entry: str) -> bool:
    return bool(PIN_RE.match(str(entry).strip()))


def load_install_pins(project_root, profile_name: str, profiles_dir: Path = Path("profiles")):
    """Read install.pip entries via a stdlib line parser (no YAML needed).

    Returns the pin list, or None when the profile or block is absent.
    """
    root = Path(project_root)
    profiles_path = Path(profiles_dir)
    if not profiles_path.is_absolute():
        profiles_path = root / profiles_path
    path = profiles_path / f"{profile_name}.yaml"
    if not path.exists():
        return None

    pins = []
    in_install = False
    in_pip = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not in_install:
            if re.match(r"^install:\s*$", line):
                in_install = True
            continue
        if line.strip() and not line[0].isspace():
            break
        pip_match = re.match(r"^\s+pip:\s*(.*)$", line)
        if pip_match:
            rest = pip_match.group(1).strip()
            if rest.startswith("["):
                inner = rest.strip()[1:-1] if rest.endswith("]") else rest[1:]
                pins = [p.strip().strip("'\"") for p in inner.split(",") if p.strip()]
                return pins or None
            in_pip = True
            continue
        if in_pip:
            item_match = re.match(r"^\s*-\s+(.+?)\s*$", line)
            if item_match:
                pins.append(item_match.group(1).strip().strip("'\""))
            elif line.strip():
                in_pip = False
    return pins or None
