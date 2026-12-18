"""Office readers (Phase 2): .pptx, .xlsx, legacy .doc via LibreOffice.

Libraries are imported lazily. .doc conversion needs the LibreOffice
binary on PATH; without it the reader fails with install instructions.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path


def _read_pptx_file(filepath: str) -> str:
    from pptx import Presentation

    prs = Presentation(filepath)
    lines = []
    for i, slide in enumerate(prs.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    texts.append(text.replace("\n", " | "))
        if texts:
            lines.append(f"Slide {i}: " + " | ".join(texts))
    return "\n".join(lines)


def _read_xlsx_file(filepath: str) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(filepath, data_only=True, read_only=True)
    lines = []
    for ws in wb.worksheets:
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None and str(c).strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            lines.append(f"Sheet {ws.title}: " + "; ".join(rows))
    wb.close()
    return "\n".join(lines)


def _read_doc_file(filepath: str) -> str:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError(
            "LibreOffice required to read .doc files. Install: "
            "Windows: winget install TheDocumentFoundation.LibreOffice; "
            "Linux: apt install libreoffice; "
            "macOS: brew install --cask libreoffice"
        )
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [soffice, "--headless", "--convert-to", "docx", "--outdir", tmp, str(filepath)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"LibreOffice conversion failed: {result.stderr.strip()}")
        converted = Path(tmp) / (Path(filepath).stem + ".docx")
        from components.loaders.readers.docx import _read_docx_file

        return _read_docx_file(str(converted))
