"""PDF reader for .pdf files (Phase 1) using pypdf."""

import os

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False


def _read_pdf_file(filepath: str) -> str:
    """Read a PDF file and extract text from its pages."""
    if not PYPDF_AVAILABLE:
        raise ImportError("pypdf is not installed. Install with: pip install pypdf")
    
    reader = PdfReader(filepath)
    text_parts = []
    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        except Exception:
            text_parts.append("")
    
    return "\n".join(text_parts)


def discover(folder: str, recursive: bool, types: list[str]) -> list[dict]:
    """Discover and read PDF files matching the given types.

    Args:
        folder: Path to the documents folder
        recursive: Whether to include subfolders
        types: List of file extensions to include (e.g., ['.pdf'])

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
            text = _read_text_file if ext != ".pdf" else _read_pdf_file(str(filepath))
            # For PDF, use the PDF-specific reader
            if ext == ".pdf":
                text = _read_pdf_file(str(filepath))
            
            rel_path = filepath.relative_to(folder_path) if folder_path else filepath
            # We need to read the file separately for PDF
            documents.append({
                "text": text,
                "metadata": {
                    "source": str(filepath),
                    "type": "pdf",
                    "file": str(filepath.name),
                    "pages": len(PdfReader(str(filepath)).pages) if PYPDF_AVAILABLE else 0,
                },
            })
            file_count["loaded"] += 1
        except Exception as e:
            file_count["failed"] += 1
            # Record the error reason
            documents.append({
                "text": "",
                "metadata": {
                    "source": str(filepath),
                    "type": "pdf",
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
        types: List of file extensions to include (e.g., ['.pdf'])

    Returns:
        List of dictionaries with 'text' and 'metadata' keys
    """
    return discover(folder, recursive, types)