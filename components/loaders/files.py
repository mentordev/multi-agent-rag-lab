"""Loader discovery and per-type reader dispatch (Phase 1 + 2).

Single walker over the documents folder. Each supported file is read by
its type reader; results are grouped into loaded / skipped / failed
with reasons, per the ingest report contract. Images follow the
profile's image_mode (describe | ocr | skip); descriptions are cached
by file hash in a caller-supplied cache dict so unchanged images are
not sent to the vision model again.
"""

from pathlib import Path

from components.loaders.readers.csv_json import _read_csv_file, _read_json_file
from components.loaders.readers.docx import _read_docx_file
from components.loaders.readers.html import _read_html_file
from components.loaders.readers.images import IMAGE_TYPES, read_image_file
from components.loaders.readers.office import _read_doc_file, _read_pptx_file, _read_xlsx_file
from components.loaders.readers.pdf import _read_pdf_file
from components.loaders.readers.text import _read_text_file
from lab.ingest_state import hash_file

READERS = {
    ".txt": _read_text_file,
    ".md": _read_text_file,
    ".rst": _read_text_file,
    ".log": _read_text_file,
    ".pdf": _read_pdf_file,
    ".docx": _read_docx_file,
    ".csv": _read_csv_file,
    ".json": _read_json_file,
    ".html": _read_html_file,
    ".htm": _read_html_file,
    ".pptx": _read_pptx_file,
    ".xlsx": _read_xlsx_file,
    ".doc": _read_doc_file,
}


def supported_types() -> list[str]:
    return sorted(set(READERS) | IMAGE_TYPES)


def read_file(path, image_mode: str = "skip", describe_fn=None) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_TYPES:
        return read_image_file(str(path), image_mode=image_mode, describe_fn=describe_fn)
    reader = READERS.get(suffix)
    if reader is None:
        raise ValueError(f"Unsupported file type: {suffix or '(none)'}")
    return reader(str(path))


def load_documents(folder: str, recursive: bool, types: list[str],
                   image_mode: str = "skip", describe_fn=None, describe_cache=None):
    """Load readable documents under folder.

    Returns (documents, report) where report has loaded sources and
    skipped/failed entries with reasons. Document text is never logged.
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Documents folder not found: {folder}")

    wanted = {(t.lower() if t.startswith(".") else f".{t.lower()}") for t in types}
    documents = []
    report = {"loaded": [], "skipped": [], "failed": []}

    paths = sorted(folder_path.rglob("*")) if recursive else sorted(folder_path.glob("*"))
    for filepath in paths:
        if not filepath.is_file() or filepath.name.startswith("."):
            continue
        ext = filepath.suffix.lower()
        source = filepath.relative_to(folder_path).as_posix()
        if ext not in wanted:
            report["skipped"].append({
                "source": source, "file": filepath.name,
                "reason": f"type not in profile types: {ext or '(none)'}",
            })
            continue
        if ext in IMAGE_TYPES and image_mode == "skip":
            report["skipped"].append({
                "source": source, "file": filepath.name,
                "reason": "image_mode: skip",
            })
            continue
        try:
            if ext in IMAGE_TYPES and image_mode == "describe":
                if describe_fn is None:
                    raise RuntimeError("image_mode: describe requires a vision-capable LLM")
                digest = hash_file(filepath)
                cached = describe_cache.get(source) if describe_cache is not None else None
                if cached and cached.get("hash") == digest:
                    text = cached.get("text", "")
                else:
                    text = describe_fn(source) or ""
                    if describe_cache is not None:
                        describe_cache[source] = {"hash": digest, "text": text}
            else:
                text = read_file(filepath, image_mode=image_mode, describe_fn=describe_fn)
        except Exception as e:
            report["failed"].append({"source": source, "file": filepath.name, "reason": str(e)})
            continue
        if not text.strip():
            reason = "no text layer" if ext == ".pdf" else "empty file"
            report["skipped"].append({"source": source, "file": filepath.name, "reason": reason})
            continue
        documents.append({
            "text": text,
            "metadata": {"source": source, "type": ext.lstrip("."), "file": filepath.name},
        })
        report["loaded"].append(source)
    return documents, report
