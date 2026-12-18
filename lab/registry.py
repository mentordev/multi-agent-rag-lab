"""Registry for loading and merging settings, building RAG components (Phase 1+2)."""

import os
import re
import shutil
import sys
import yaml
from pathlib import Path

try:
    from dotenv import load_dotenv
    LOAD_DOTENV_AVAILABLE = True
except ImportError:
    LOAD_DOTENV_AVAILABLE = False


# ─── Imports for Phase 2 component adapters ──────────────────────────
from components.interfaces import Embedder, VectorStore, Retriever, LLM, Orchestrator

class RagResult(dict):
    """build_rag() result: component dict with an ask() shortcut."""

    def ask(self, question: str) -> dict:
        return self["orchestrator"].ask(question)


# Adapter classes are imported lazily inside build_rag() so a profile only
# loads the packages its own environment provides.
# ────────────────────────────────────────────────────────────────────


def _resolve_path(path_str: str, project_root: Path) -> Path:
    """Resolve a document path relative to the project root."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return project_root / path


def load_profile(profile_path: Path) -> dict:
    """Load a profile YAML file.

    Args:
        profile_path: Path to the profile YAML file

    Returns:
        Profile settings dictionary
    """
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with open(profile_path, "r", encoding="utf-8") as f:
        profile = yaml.safe_load(f) or {}
    return profile


def load_settings(settings_path: Path) -> dict:
    """Load the shared settings YAML file.

    Args:
        settings_path: Path to settings.yaml

    Returns:
        Shared settings dictionary
    """
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    with open(settings_path, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f) or {}
    return settings


def resolve_config(project_root: Path, profile_name: str,
                   profiles_dir: Path = Path("profiles")) -> dict:
    """Resolve the full configuration by merging profile and shared settings.

    Resolution order (highest priority first):
    1. Values in the profile YAML
    2. Values in config/settings.yaml
    3. Built-in defaults

    Args:
        project_root: Path to the project root directory
        profile_name: Name of the profile to load (without .yaml extension)
        profiles_dir: Path to the profiles directory

    Returns:
        Resolved configuration dictionary
    """
    project_root = Path(project_root)
    # 1. Load built-in defaults
    defaults = {
        "documents": {
            "path": "documents",
            "recursive": True,
            "types": [".pdf", ".txt", ".md"],
        },
        "chunking": {
            "chunk_size": 800,
            "chunk_overlap": 120,
        },
        "storage": {
            "root": "storage",
        },
    }

    # 2. Load shared settings
    settings_path = project_root / "config" / "settings.yaml"
    shared_settings = load_settings(settings_path) if settings_path.exists() else {}

    # 3. Load profile
    profiles_path = Path(profiles_dir)
    if not profiles_path.is_absolute():
        profiles_path = project_root / profiles_path
    profile_path = profiles_path / f"{profile_name}.yaml"
    profile = load_profile(profile_path) if profile_path.exists() else {}

    # 4. Merge: defaults < shared < profile
    config = {}

    # Start with defaults
    for key, value in defaults.items():
        config[key] = value

    # Overlay shared settings
    for key, value in shared_settings.items():
        if key in config:
            if isinstance(config[key], dict) and isinstance(value, dict):
                config[key] = {**config[key], **value}
            else:
                config[key] = value
        else:
            config[key] = value

    # Overlay profile settings (highest priority)
    for key, value in profile.items():
        if key in config:
            if isinstance(config[key], dict) and isinstance(value, dict):
                config[key] = {**config[key], **value}
            else:
                config[key] = value
        else:
            config[key] = value

    # Resolve document paths
    if "documents" in config and "path" in config["documents"]:
        config["documents"]["path"] = str(
            _resolve_path(config["documents"]["path"], project_root)
        )

    return config


def build_rag(profile_name: str, project_root: Path = Path("."),
              profiles_dir: Path = Path("profiles")):
    """Build a RAG instance from a profile configuration.

    Args:
        profile_name: Name of the profile to build (e.g., "openai-langchain-chroma")
        project_root: Path to the project root directory
        profiles_dir: Path to the profiles directory

    Returns:
        Configured RAG system ready for use
    """
    # Resolve configuration
    config = resolve_config(project_root, profile_name, profiles_dir)

    # Print resolved settings (like labctl check does)
    print(f"Resolved configuration for profile: {profile_name}")
    print(f"  Documents path: {config.get('documents', {}).get('path', 'N/A')}")
    print(f"  Recursive: {config.get('documents', {}).get('recursive', False)}")
    print(f"  Document types: {config.get('documents', {}).get('types', [])}")
    print(f"  Chunk size: {config.get('chunking', {}).get('chunk_size', 800)}")
    print(f"  Chunk overlap: {config.get('chunking', {}).get('chunk_overlap', 120)}")
    print(f"  Storage root: {config.get('storage', {}).get('root', 'storage')}")

    # ── Build component instances ─────────────────────────────────────
    # Extract component config from profile
    components = config.get("components", {})
    embedder_cfg = components.get("embedder", {})
    llm_cfg = components.get("llm", {})
    vector_store_cfg = components.get("vector_store", {})
    retriever_cfg = components.get("retriever", {})
    orchestrator_cfg = components.get("orchestrator", {})

    def _provider(cfg, default):
        if isinstance(cfg, str):
            return cfg
        return cfg.get("provider") or cfg.get("framework") or default

    def _model(cfg, default):
        return cfg.get("model", default) if isinstance(cfg, dict) else default

    from components.embedders.openai import OpenAIEmbedder
    from components.stores.chroma import ChromaVectorStore

    embedder_provider = _provider(embedder_cfg, "freellmapi")
    if embedder_provider == "openai":
        embedder: Embedder = OpenAIEmbedder(
            model=_model(embedder_cfg, "text-embedding-3-small"),
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
    elif embedder_provider == "freellmapi":
        from components.embedders.freellmapi import FreeLLMAPIEmbedder
        embedder = FreeLLMAPIEmbedder(model=_model(embedder_cfg, "auto"))
    else:
        raise ValueError(f"Embedder provider '{embedder_provider}' not implemented")

    storage_root = Path(config.get("storage", {}).get("root", "storage"))
    if not storage_root.is_absolute():
        storage_root = project_root / storage_root
    vs_provider = _provider(vector_store_cfg, "chroma")
    if vs_provider == "chroma":
        vector_store: VectorStore = ChromaVectorStore(
            collection_name=profile_name,
            persist_path=str(storage_root),
        )
    elif vs_provider == "faiss":
        from components.stores.faiss import FaissVectorStore
        vector_store = FaissVectorStore(
            collection_name=profile_name,
            persist_path=str(storage_root),
        )
    elif vs_provider == "qdrant":
        from components.stores.qdrant import QdrantVectorStore
        vector_store = QdrantVectorStore(
            collection_name=profile_name,
            persist_path=str(storage_root / "qdrant"),
        )
    elif vs_provider == "pgvector":
        from components.stores.pgvector import PgVectorStore
        vector_store = PgVectorStore(collection_name=profile_name)
    else:
        raise ValueError(f"Vector store provider '{vs_provider}' not implemented")

    # Initialize LLM
    llm_temperature = llm_cfg.get("temperature", 0) if isinstance(llm_cfg, dict) else 0
    llm_provider = _provider(llm_cfg, "freellmapi")
    if llm_provider == "openai":
        from components.llms.openai import OpenAILLM
        llm: LLM = OpenAILLM(
            model=_model(llm_cfg, "gpt-4o-mini"),
            temperature=llm_temperature,
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
    elif llm_provider == "freellmapi":
        from components.llms.freellmapi import FreeLLMAPILLM
        llm = FreeLLMAPILLM(
            model=_model(llm_cfg, "auto"),
            temperature=llm_temperature,
        )
    else:
        raise ValueError(f"LLM provider '{llm_provider}' not implemented")

    # Initialize retriever
    search_k = retriever_cfg.get("top_k", 4) if isinstance(retriever_cfg, dict) else 4
    retriever_provider = _provider(retriever_cfg, "langchain")
    if retriever_provider == "langchain":
        from components.retrievers.langchain import LangChainRetriever
        retriever: Retriever = LangChainRetriever(
            vector_store=vector_store, llm=llm, embedder=embedder, search_k=search_k,
        )
    elif retriever_provider == "llamaindex":
        from components.retrievers.llamaindex import LlamaIndexRetriever
        retriever = LlamaIndexRetriever(
            vector_store=vector_store, embedder=embedder, search_k=search_k,
        )
    elif retriever_provider == "haystack":
        from components.retrievers.haystack import HaystackRetriever
        retriever = HaystackRetriever(
            vector_store=vector_store, embedder=embedder, search_k=search_k,
        )
    else:
        raise ValueError(f"Retriever provider '{retriever_provider}' not implemented")

    # Initialize orchestrator
    if _provider(orchestrator_cfg, "plain_python") != "plain_python":
        raise ValueError(f"Orchestrator provider '{_provider(orchestrator_cfg, 'plain_python')}' not implemented")
    from components.orchestrators.plain_python import PlainPythonOrchestrator
    orchestrator: Orchestrator = PlainPythonOrchestrator(
        retriever=retriever,
        llm=llm,
    )

    # Return (config, components) dict with ask() shortcut for full usability
    return RagResult({
        "config": config,
        "embedder": embedder,
        "vector_store": vector_store,
        "llm": llm,
        "retriever": retriever,
        "orchestrator": orchestrator,
    })


def check_profile(profile_name: str, project_root: Path = Path("."),
                  profiles_dir: Path = Path("profiles")):
    """Check a profile for completeness and validity.

    Args:
        profile_name: Name of the profile to check
        project_root: Path to the project root directory
        profiles_dir: Path to the profiles directory

    Returns:
        Tuple of (is_valid, resolved_config, missing_items)
    """
    # Resolve configuration
    config = resolve_config(project_root, profile_name, profiles_dir)

    # Load .env from project root if available (for local development)
    if LOAD_DOTENV_AVAILABLE:
        dotenv_path = project_root / ".env"
        if dotenv_path.exists():
            load_dotenv(dotenv_path)

    missing = []

    # Check documents path exists
    docs_path = config.get("documents", {}).get("path", "")
    if docs_path and not os.path.exists(docs_path):
        missing.append(f"Documents path does not exist: {docs_path}")

    # Check required env keys
    requires = config.get("requires", {})
    env_keys = requires.get("env", [])
    # Note: We don't print key values, just report presence
    if env_keys:
        present_keys = [k for k in env_keys if k in os.environ]
        missing_env = [k for k in env_keys if k not in os.environ]
        if missing_env:
            missing.append(f"Missing required env keys: {', '.join(missing_env)}")

    # Check chunk settings validation
    chunk_size = config.get("chunking", {}).get("chunk_size", 800)
    chunk_overlap = config.get("chunking", {}).get("chunk_overlap", 120)
    if chunk_size <= 0:
        missing.append(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap >= chunk_size:
        missing.append(f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})")

    # Check that all types in profile have readers
    doc_types = config.get("documents", {}).get("types", [])
    # In Phase 1, we check for basic reader coverage
    phase1_readers = [
        ".txt", ".md", ".rst", ".log", ".pdf", ".docx",
        ".csv", ".json", ".html", ".htm", ".pptx", ".xlsx", ".doc",
        ".png", ".jpg", ".jpeg", ".gif", ".tiff",
    ]
    for doc_type in doc_types:
        ext = doc_type.lower() if doc_type.startswith(".") else f".{doc_type.lower()}"
        if ext not in phase1_readers:
            missing.append(f"No reader for document type: {doc_type}")

    # Phase 2 system requirements
    normalized_types = {
        t.lower() if t.startswith(".") else f".{t.lower()}" for t in doc_types
    }
    if ".doc" in normalized_types and not (shutil.which("soffice") or shutil.which("libreoffice")):
        missing.append(
            "LibreOffice required for .doc files. Install: "
            "Windows: winget install TheDocumentFoundation.LibreOffice; "
            "Linux: apt install libreoffice; "
            "macOS: brew install --cask libreoffice"
        )
    image_mode = config.get("documents", {}).get("image_mode", "skip")
    has_images = bool(normalized_types & {".png", ".jpg", ".jpeg", ".gif", ".tiff"})
    if has_images and image_mode == "ocr" and not shutil.which("tesseract"):
        missing.append(
            "Tesseract required for image_mode: ocr. Install: "
            "Windows: UB Mannheim build from GitHub (add to PATH); "
            "Linux: apt install tesseract-ocr; "
            "macOS: brew install tesseract"
        )
    if has_images and image_mode == "describe":
        llm_cfg_val = config.get("components", {}).get("llm", "freellmapi")
        llm_provider_val = (
            llm_cfg_val if isinstance(llm_cfg_val, str)
            else (llm_cfg_val.get("provider") or llm_cfg_val.get("framework") or "freellmapi")
        )
        if llm_provider_val not in ("openai", "freellmapi"):
            missing.append("image_mode: describe requires a vision-capable model in components.llm")
    vs_cfg_val = config.get("components", {}).get("vector_store", "chroma")
    vs_provider_val = vs_cfg_val if isinstance(vs_cfg_val, str) else vs_cfg_val.get("provider", "chroma")
    if vs_provider_val == "pgvector" and not (os.environ.get("PGVECTOR_DSN") or os.environ.get("DATABASE_URL")):
        missing.append("pgvector requires PGVECTOR_DSN or DATABASE_URL environment variable")

    # Generated-pins enforcer (Section 4.4)
    install_cfg = config.get("install", {})
    pins = install_cfg.get("pip") if isinstance(install_cfg, dict) else None
    pin_pattern = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*(\[[^\]]+\])?==[^\s]+$")
    if not pins:
        missing.append(
            f"install.pip has no generated pins; run: labctl generate {profile_name}"
        )
    else:
        unpinned = [p for p in pins if not pin_pattern.match(str(p).strip())]
        if unpinned:
            missing.append(
                f"Unpinned install.pip entries: {', '.join(str(u) for u in unpinned)}; "
                f"run: labctl generate {profile_name}"
            )
        profiles_path = Path(profiles_dir)
        if not profiles_path.is_absolute():
            profiles_path = project_root / profiles_path
        seen_pins = {}
        for other_path in sorted(profiles_path.glob("*.yaml")):
            try:
                other = load_profile(other_path)
            except Exception:
                continue
            other_pins = (other.get("install") or {}).get("pip") or []
            for entry in other_pins:
                entry = str(entry).strip()
                if "==" not in entry:
                    continue
                pkg, version = entry.split("==", 1)
                pkg = pkg.split("[")[0].lower()
                seen_pins.setdefault(pkg, set()).add(version)
        for pkg, versions in sorted(seen_pins.items()):
            if len(versions) > 1:
                missing.append(
                    f"Shared package pin mismatch for {pkg}: {', '.join(sorted(versions))}; "
                    "regenerate all profiles with labctl generate"
                )

    is_valid = len(missing) == 0
    return is_valid, config, missing


def ingest_profile(profile_name: str, project_root: Path = Path("."),
                   profiles_dir: Path = Path("profiles"), rebuild: bool = False,
                   components: dict | None = None) -> dict:
    """Ingest documents for a profile with incremental change detection.

    Reads files via the loader, splits, embeds, and stores only new or
    changed files (all files when rebuild=True). Deleted files are
    removed from the store. Returns the loader report plus chunk count,
    processed/unchanged/deleted source lists.
    """
    from components.loaders.files import load_documents
    from components.splitters.recursive import split
    from lab.ingest_state import diff_sources, hash_file, load_ingest_state, load_state, save_ingest_state, save_state

    project_root = Path(project_root)
    config = resolve_config(project_root, profile_name, profiles_dir)
    if components is None:
        components = build_rag(profile_name, project_root, profiles_dir)
    embedder = components["embedder"]
    vector_store = components["vector_store"]

    docs_cfg = config.get("documents", {})
    folder = Path(docs_cfg.get("path", "documents"))
    if not folder.is_absolute():
        folder = (project_root / folder).resolve()

    storage_root = Path(config.get("storage", {}).get("root", "storage"))
    if not storage_root.is_absolute():
        storage_root = project_root / storage_root
    state_path = storage_root / profile_name / "ingest_state.json"
    state, chunk_meta = load_ingest_state(state_path)
    describe_cache_path = storage_root / profile_name / "image_descriptions.json"
    describe_cache = load_state(describe_cache_path)

    documents, report = load_documents(
        str(folder), docs_cfg.get("recursive", True), docs_cfg.get("types", []),
        image_mode=docs_cfg.get("image_mode", "skip"),
        describe_fn=getattr(components.get("llm"), "describe_image", None),
        describe_cache=describe_cache,
    )

    current = {}
    doc_by_source = {}
    for doc in documents:
        source = doc["metadata"]["source"]
        doc_by_source[source] = doc
        current[source] = hash_file(folder / source)

    chunk_cfg = config.get("chunking", {})
    chunk_size = chunk_cfg.get("chunk_size", 800)
    chunk_overlap = chunk_cfg.get("chunk_overlap", 120)
    if chunk_meta and not rebuild and (
        chunk_meta.get("chunk_size") != chunk_size
        or chunk_meta.get("chunk_overlap") != chunk_overlap
    ):
        raise ValueError(
            f"Chunk settings changed (stored chunk_size={chunk_meta.get('chunk_size')} "
            f"chunk_overlap={chunk_meta.get('chunk_overlap')}, current chunk_size={chunk_size} "
            f"chunk_overlap={chunk_overlap}). Run: labctl ingest {profile_name} --rebuild"
        )

    changed, unchanged, deleted = diff_sources(current, state, rebuild)
    for source in deleted:
        vector_store.delete(source)
        state.pop(source, None)

    chunks_added = 0
    processed = []
    for source in changed:
        vector_store.delete(source)
        chunks = split([doc_by_source[source]], chunk_size, chunk_overlap)
        if not chunks:
            continue
        vectors = embedder.embed_documents([c["text"] for c in chunks])
        vector_store.add(chunks, vectors)
        chunks_added += len(chunks)
        processed.append(source)
        state[source] = current[source]

    save_ingest_state(state_path, state, {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap})
    if describe_cache:
        save_state(describe_cache_path, describe_cache)
    report.update({
        "chunks": chunks_added,
        "processed": processed,
        "unchanged": unchanged,
        "deleted": deleted,
        "rebuild": rebuild,
    })
    return report


# Example usage
if __name__ == "__main__":
    # Simulate labctl check command
    import sys
    if len(sys.argv) > 1:
        profile = sys.argv[1]
        is_valid, config, missing = check_profile(profile)
        if is_valid:
            print(f"Profile '{profile}': VALID")
        else:
            print(f"Profile '{profile}': INVALID")
            for item in missing:
                print(f"  - {item}")
    else:
        print("Usage: labctl check <profile>")