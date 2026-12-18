"""Phase 2 reader tests: csv/json/html/pptx/xlsx/doc/images."""
import base64
import os
import shutil
import sys

sys.path.insert(0, os.getcwd())

import pytest

from components.loaders.files import load_documents

ALL_TYPES = [
    ".pdf", ".txt", ".md", ".docx", ".csv", ".json",
    ".html", ".htm", ".pptx", ".xlsx", ".png", ".jpg",
]
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def test_csv_reader_keeps_header(tmp_path):
    (tmp_path / "data.csv").write_text("name,score\nada,10\nbob,7\n", encoding="utf-8")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert len(docs) == 1
    assert "name, score" in docs[0]["text"]
    assert "name=ada" in docs[0]["text"]
    assert "score=10" in docs[0]["text"]
    assert report["failed"] == []


def test_json_reader_flattens(tmp_path):
    (tmp_path / "data.json").write_text(
        '{"title": "RAG notes", "meta": {"pages": 3}}', encoding="utf-8"
    )

    docs, _ = load_documents(str(tmp_path), True, ALL_TYPES)

    assert "title: RAG notes" in docs[0]["text"]
    assert "meta.pages: 3" in docs[0]["text"]


def test_html_reader_visible_text_only(tmp_path):
    (tmp_path / "page.html").write_text(
        "<html><head><script>secret()</script></head>"
        "<body><h1>Heading</h1><p>Visible body text.</p></body></html>",
        encoding="utf-8",
    )

    docs, _ = load_documents(str(tmp_path), True, ALL_TYPES)

    assert "Heading" in docs[0]["text"]
    assert "Visible body text." in docs[0]["text"]
    assert "secret" not in docs[0]["text"]


def test_pptx_reader_keeps_slide_context(tmp_path):
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches

    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(1)).text_frame.text = "FAISS search"
    prs.save(str(tmp_path / "deck.pptx"))

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert len(docs) == 1
    assert "Slide 1:" in docs[0]["text"]
    assert "FAISS search" in docs[0]["text"]
    assert report["failed"] == []


def test_xlsx_reader_keeps_sheet_context(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    ws.append(["name", "score"])
    ws.append(["ada", 10])
    wb.save(str(tmp_path / "book.xlsx"))

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES)

    assert len(docs) == 1
    assert "Sheet Data:" in docs[0]["text"]
    assert "ada" in docs[0]["text"]
    assert report["failed"] == []


def test_doc_without_libreoffice_fails_with_hint(tmp_path):
    if shutil.which("soffice") or shutil.which("libreoffice"):
        pytest.skip("LibreOffice present: .doc path covered by conversion failure/pass")
    (tmp_path / "legacy.doc").write_bytes(b"not a real doc")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES + [".doc"])

    assert docs == []
    assert "LibreOffice" in report["failed"][0]["reason"]


def test_image_skip_mode(tmp_path):
    (tmp_path / "pic.png").write_bytes(PNG_1X1)

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES, image_mode="skip")

    assert docs == []
    assert report["skipped"][0]["reason"] == "image_mode: skip"


def test_image_describe_cached_by_hash(tmp_path):
    (tmp_path / "pic.png").write_bytes(PNG_1X1)
    calls = []

    def fake_describe(path):
        calls.append(path)
        return "A tiny test image."

    cache = {}
    docs1, _ = load_documents(str(tmp_path), True, ALL_TYPES, image_mode="describe",
                               describe_fn=fake_describe, describe_cache=cache)
    docs2, _ = load_documents(str(tmp_path), True, ALL_TYPES, image_mode="describe",
                               describe_fn=fake_describe, describe_cache=cache)

    assert docs1[0]["text"] == "A tiny test image."
    assert docs2[0]["text"] == "A tiny test image."
    assert len(calls) == 1


def test_image_describe_without_llm_failed(tmp_path):
    (tmp_path / "pic.png").write_bytes(PNG_1X1)

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES, image_mode="describe")

    assert docs == []
    assert "vision" in report["failed"][0]["reason"]


def test_image_ocr_without_tesseract_failed(tmp_path):
    if shutil.which("tesseract"):
        pytest.skip("Tesseract present")
    Image = pytest.importorskip("PIL.Image")
    Image.new("RGB", (1, 1)).save(tmp_path / "pic.png")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES, image_mode="ocr")

    assert docs == []
    assert "Tesseract" in report["failed"][0]["reason"]


def test_mixed_folder_report(tmp_path):
    (tmp_path / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "data.json").write_text('{"k": "v"}', encoding="utf-8")
    (tmp_path / "page.html").write_text("<p>hello</p>", encoding="utf-8")
    (tmp_path / "pic.png").write_bytes(PNG_1X1)
    (tmp_path / "legacy.doc").write_bytes(b"legacy")

    docs, report = load_documents(str(tmp_path), True, ALL_TYPES + [".doc"], image_mode="skip")

    loaded_files = {d["metadata"]["file"] for d in docs}
    assert {"data.csv", "data.json", "page.html"} <= loaded_files
    assert any(s["file"] == "pic.png" and s["reason"] == "image_mode: skip" for s in report["skipped"])
    assert any(f["file"] == "legacy.doc" for f in report["failed"])
