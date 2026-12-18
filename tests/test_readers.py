"""Reader tests: normal, empty, and unsupported files per Phase 1 type."""
import os
import sys

sys.path.insert(0, os.getcwd())

import pytest

from components.loaders.files import load_documents, read_file

ALL_TYPES = [".pdf", ".txt", ".md", ".docx"]


def make_pdf(lines):
    parts = ["BT /F1 12 Tf 50 750 Td 14 TL"]
    for i, line in enumerate(lines):
        esc = line.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
        parts.append(f"({esc}) Tj" if i == 0 else f"T* ({esc}) Tj")
    parts.append("ET")
    stream = "\n".join(parts).encode("utf-8")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def make_docx(path, paragraphs):
    from docx import Document

    doc = Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    doc.save(str(path))


def test_text_reader_loads_txt_and_md(tmp_path):
    (tmp_path / "a.txt").write_text("hello text world", encoding="utf-8")
    (tmp_path / "b.md").write_text("# heading\nmarkdown body", encoding="utf-8")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert len(docs) == 2
    assert report["failed"] == []


def test_text_empty_file_skipped(tmp_path):
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert docs == []
    assert report["skipped"][0]["reason"] == "empty file"


def test_pdf_reader_normal(tmp_path):
    (tmp_path / "a.pdf").write_bytes(make_pdf(["Chroma stores chunk embeddings.", "Second line."]))

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert len(docs) == 1
    assert "Chroma stores chunk embeddings." in docs[0]["text"]
    assert docs[0]["metadata"]["type"] == "pdf"
    assert report["failed"] == []


def test_pdf_no_text_layer_skipped(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(612, 792)
    with open(tmp_path / "blank.pdf", "wb") as f:
        writer.write(f)

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert docs == []
    assert report["skipped"][0]["reason"] == "no text layer"


def test_docx_reader_normal(tmp_path):
    make_docx(tmp_path / "a.docx", ["Chunking uses the profile settings.", "Second paragraph."])

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert len(docs) == 1
    assert "Chunking uses the profile settings." in docs[0]["text"]
    assert report["failed"] == []


def test_docx_empty_skipped(tmp_path):
    make_docx(tmp_path / "empty.docx", [])

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert docs == []
    assert report["skipped"][0]["reason"] == "empty file"


def test_unsupported_type_skipped_and_read_file_raises(tmp_path):
    (tmp_path / "a.xyz").write_text("data", encoding="utf-8")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert docs == []
    assert "not in profile types" in report["skipped"][0]["reason"]
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_file(tmp_path / "a.xyz")


def test_corrupt_pdf_reported_failed(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"this is not a pdf")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert docs == []
    assert len(report["failed"]) == 1
    assert report["failed"][0]["reason"]
