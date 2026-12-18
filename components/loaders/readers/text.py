"""Text reader for .txt, .md, .rst, .log files (Phase 1)."""

import os


def _read_text_file(filepath: str) -> str:
    """Read a text file and return its content."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def discover(folder: str, recursive: bool, types: list[str]) -> list[dict]:
    """Discover and read files matching the given types.

    Args:
        folder: Path to the documents folder
        recursive: Whether to include subfolders
        types: List of file extensions to include (e.g., ['.txt', '.md'])

    Returns:
        List of dictionaries with 'text' and 'metadata' keys
    """
    import pathlib

    folder_path = pathlib.Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder}")

    documents = []
    file_count = {"loaded": 0, "skipped": 0, "failed": 0}

    # Walk through files
    if recursive:
        files = folder_path.rglob("*")
    else:
        files = folder_path.glob("*")

    for filepath in sorted(files):
        if not filepath.is_file():
            continue

        ext = filepath.suffix.lower()
        if ext not in types:
            file_count["skipped"] += 1
            continue

        try:
            text = _read_text_file(str(filepath))
            rel_path = filepath.relative_to(folder_path) if folder_path else filepath
            documents.append({
                "text": text,
                "metadata": {
                    "source": str(filepath),
                    "type": ext.lstrip("."),
                    "file": str(filepath.name),
                },
            })
            file_count["loaded"] += 1
        except Exception as e:
            file_count["failed"] += 1
            # Continue processing other files

    return documents


def load(folder: str, recursive: bool, types: list[str]) -> list[dict]:
    """Load documents from the specified folder.

    This is the main entry point called by the pipeline.

    Args:
        folder: Path to the documents folder (relative to project root or absolute)
        recursive: Whether to include subfolders
        types: List of file extensions to include (e.g., ['.txt', '.md', '.rst', '.log'])

    Returns:
        List of dictionaries with 'text' and 'metadata' keys
    """
    return discover(folder, recursive, types)