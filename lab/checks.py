"""Prerequisite checks for Python version, env keys, document paths, etc. (Phase 1)."""

import os
import sys
import platform
from pathlib import Path


def check_python_version() -> tuple[bool, str]:
    """Check that the running Python interpreter is exactly 3.14.x.

    Returns:
        Tuple of (meets_requirement, message)
        *meets_requirement* is True only when sys.version_info.minor == 14.
    """
    version_parts = sys.version_info[:3]  # (major, minor, micro)
    # Enforce Python 3.14 minor version; reject 3.12, 3.13, 3.15, etc.
    if version_parts[0] == 3 and version_parts[1] == 14:
        micro = version_parts[2]
        return True, f"Python {version_parts[0]}.{version_parts[1]}.{micro} == 3.14.x (verified)"
    else:
        found = f"{version_parts[0]}.{version_parts[1]}.{version_parts[2]}"
        expected = "3.14.x"
        return False, f"Python {found} != {expected}; Python 3.14.x is required. " \
                      f"Install Python 3.14.11 from python.org, verify with `py -3.14 --version` (Windows) or `python3.14 --version` (Linux/macOS), " \
                      f"then re-run. No virtual environment was created and no packages were installed."


def check_env_keys(keys: list[str]) -> tuple[bool, str]:
    """Check if required environment keys are present.

    Args:
        keys: List of environment variable names to check

    Returns:
        Tuple of (all_present, message)
        Note: Message never prints key values for security.
    """
    missing = [k for k in keys if k not in os.environ]
    present = [k for k in keys if k in os.environ]

    if missing:
        # Report that keys are missing without printing values
        count = len(missing)
        key_list = ", ".join(missing[:3])  # Show first 3 only
        if count > 3:
            key_list += f" and {count - 3} more"
        return False, f"Missing {count} required environment key(s): {key_list}"
    
    return True, f"All {len(keys)} required environment key(s) present"


def check_document_path(path: str) -> tuple[bool, str]:
    """Check if the document path exists.

    Args:
        path: Path to the documents folder

    Returns:
        Tuple of (path_exists, message)
    """
    p = Path(path)
    if p.exists():
        # Count files per type
        type_counts = {}
        for ext in [".pdf", ".txt", ".md", ".docx"]:
            count = len(list(p.rglob(f"*{ext}"))) if p.is_dir() else 0
            if count > 0:
                type_counts[ext] = count
        
        total_files = sum(type_counts.values()) if type_counts else 0
        return True, f"Documents path exists: {path} ({total_files} total files)"
    
    return False, f"Documents path not found: {path}"


def count_files_per_type(path: str, types: list[str], recursive: bool = True) -> dict:
    """Count files per document type under path."""
    p = Path(path)
    counts = {t: 0 for t in types}
    if not p.exists() or not p.is_dir():
        return counts
    wanted = {
        (t.lower() if t.startswith(".") else f".{t.lower()}"): t for t in types
    }
    candidates = p.rglob("*") if recursive else p.glob("*")
    for filepath in candidates:
        if filepath.is_file():
            key = wanted.get(filepath.suffix.lower())
            if key is not None:
                counts[key] += 1
    return counts


def check_chunk_settings(chunk_size: int, chunk_overlap: int) -> tuple[bool, str]:
    """Validate chunk settings.

    Args:
        chunk_size: Characters per chunk
        chunk_overlap: Characters shared between neighboring chunks

    Returns:
        Tuple of (valid, message)
    """
    if chunk_overlap >= chunk_size:
        return False, f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})"
    
    if chunk_size <= 0:
        return False, f"chunk_size must be positive, got {chunk_size}"
    
    if chunk_overlap < 0:
        return False, f"chunk_overlap must be non-negative, got {chunk_overlap}"
    
    return True, f"Chunk settings valid: size={chunk_size}, overlap={chunk_overlap}"


def check_free_disk_space(path: str, min_mb: int = 100) -> tuple[bool, str]:
    """Check if there's minimum free disk space.

    Args:
        path: Path to check disk space for
        min_mb: Minimum free space in MB

    Returns:
        Tuple of (sufficient, message)
    """
    import shutil
    total, used, free = shutil.disk_usage(path)
    free_mb = free // (1024 * 1024)
    
    if free_mb >= min_mb:
        return True, f"Free disk space sufficient: {free_mb} MB (minimum {min_mb} MB)"
    else:
        return False, f"Insufficient disk space: {free_mb} MB available, minimum {min_mb} MB required"


def check_phase1_components() -> tuple[bool, list[str], str]:
    """Check that Phase 1 component files exist.

    Returns:
        Tuple of (all_present, missing list, summary_message)
    """
    project_root = Path(".")
    missing = []
    
    # Check core Phase 1 files
    phase1_files = [
        "components/interfaces.py",
        "components/loaders/files.py",
        "components/loaders/readers/text.py",
        "components/loaders/readers/pdf.py",
        "components/loaders/readers/docx.py",
        "components/splitters/recursive.py",
        "components/embedders/openai.py",
        "components/llms/openai.py",
        "components/stores/chroma.py",
        "components/retrievers/langchain.py",
        "components/retrievers/llamaindex.py",
        "components/retrievers/haystack.py",
        "components/orchestrators/plain_python.py",
        "components/loaders/readers/csv_json.py",
        "components/loaders/readers/html.py",
        "components/loaders/readers/office.py",
        "components/loaders/readers/images.py",
        "components/stores/faiss.py",
        "components/stores/qdrant.py",
        "components/stores/pgvector.py",
        "lab/cli.py",
        "lab/registry.py",
        "lab/ingest_state.py",
    ]
    
    for file_path in phase1_files:
        if not (project_root / file_path).exists():
            missing.append(file_path)
    
    all_present = len(missing) == 0
    
    if all_present:
        return True, [], "All Phase 1 component files present"
    else:
        return False, missing, f"Missing Phase 1 files: {', '.join(missing[:5])}" + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")


def run_all_checks(profile_name: str = "freellmapi-langchain-chroma") -> dict:
    """Run all Phase 1 checks and return results.

    Args:
        profile_name: Profile name to check

    Returns:
        Dictionary with check results
    """
    project_root = Path(".")
    results = {}
    
    # Python version check
    py_meets, py_msg = check_python_version()
    results["python_version"] = {"meets_requirement": py_meets, "message": py_msg}
    
    # Document path check
    config_path = project_root / "profiles" / f"{profile_name}.yaml"
    import yaml
    if config_path.exists():
        with open(config_path, "r") as f:
            import yaml
            profile = yaml.safe_load(f) or {}
        docs_path = profile.get("documents", {}).get("path", "documents")
        path_exists, path_msg = check_document_path(docs_path)
        results["document_path"] = {"exists": path_exists, "message": path_msg}
    else:
        results["document_path"] = {"exists": False, "message": f"Profile not found: {config_path}"}
    
    # Chunk settings check (from profile, defaults 800/120)
    chunk_cfg = profile.get("chunking", {}) if 'profile' in dir() else {}
    chunk_size = chunk_cfg.get("chunk_size", 800)
    chunk_overlap = chunk_cfg.get("chunk_overlap", 120)
    valid, chunk_msg = check_chunk_settings(chunk_size, chunk_overlap)
    results["chunk_settings"] = {"valid": valid, "message": chunk_msg}

    # Types-to-reader check
    types_cfg = profile.get("documents", {}).get("types", []) if 'profile' in dir() else []
    supported_types = {
        ".txt", ".md", ".rst", ".log", ".pdf", ".docx",
        ".csv", ".json", ".html", ".htm", ".pptx", ".xlsx", ".doc",
        ".png", ".jpg", ".jpeg", ".gif", ".tiff",
    }
    unsupported = [
        t for t in types_cfg
        if (t.lower() if t.startswith(".") else f".{t.lower()}") not in supported_types
    ]
    results["types_to_reader"] = {
        "valid": not unsupported,
        "message": "All document types have readers" if not unsupported
                   else f"No reader for document types: {', '.join(unsupported)}",
    }
    
    # Free disk space check
    docs_path = profile.get("documents", {}).get("path", "documents") if 'profile' in dir() else "documents"
    disk_target = docs_path if Path(docs_path).exists() else "."
    disk_ok, disk_msg = check_free_disk_space(disk_target)
    results["disk_space"] = {"sufficient": disk_ok, "message": disk_msg}
    
    # Phase 1 components check
    components_ok, components_missing, components_msg = check_phase1_components()
    results["phase1_components"] = {
        "all_present": components_ok,
        "message": components_msg,
        "missing": components_missing,
    }
    
    return results