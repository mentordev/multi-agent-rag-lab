"""DOCX reader for .docx files (Phase 1) using python-docx."""

import os

try:
    from docx import Document
    PYDOCX_AVAILABLE = True
except ImportError:
    PYDOCX_AVAILABLE = False


def _read_docx_file(filepath: str) -> str:
    """Read a DOCX file and extract text from paragraphs and tables."""
    if not PYDOCX_AVAILABLE:
        raise ImportError("python-docx is not installed. Install with: pip install python-docx")
    
    doc = Document(filepath)
    text_parts = []
    
    # Extract text from paragraphs
    for para in doc.paragraphs:
        if para.text.strip():
            text_parts.append(para.text)
    
    # Extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = []
            for cell in row.cells:
                if cell.text.strip():
                    row_text.append(cell.text)
            if row_text:
                text_parts.append(" | ".join(row_text))
    
    return "\n".join(text_parts)


def discover(folder: str, recursive: bool, types: list[str]) -> list[dict]:
    """Discover and read .docx files matching the given types.

    Args:
        folder: Path to the documents folder
        recursive: Whether to include subfolders
        types: List of file extensions to include (e.g., ['.docx'])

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
            text = _read_docx_file(str(filepath))
            rel_path = filepath.relative_to(folder_path) if folder_path else filepath
            documents.append({
                "text": text,
                "metadata": {
                    "source": str(filepath),
                    "type": "docx",
                    "file": str(filepath.name),
                },
            })
            file_count["loaded"] += 1
        except Exception as e:
            file_count["failed"] += 1
            documents.append({
                "text": "",
                "metadata": {
                    "source": str(filepath),
                    "type": "docx",
                    "file": str(filepath.name),
                    "error": str(e),
                },
            })
            file_count["failed"] += 1

    return documents


def load(folder: str, recursive: bool, types: list[str]) -> list[dict]:
    """Load documents from the specified folder.

    This is the main entry point called by the pipeline.

    Args:
        folder: Path to the documents folder (relative to project root or absolute)
        recursive: Whether to include subfolders
        types: List of file extensions to include (e.g., ['.docx'])

    Returns:
        List of dictionaries with 'text' and 'metadata' keys
    """
    return discover(folder, recursive, types)