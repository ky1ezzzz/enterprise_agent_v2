"""Tests for magic-byte / OOXML ZIP / encoding file type detection."""

from __future__ import annotations

import zipfile
from pathlib import Path

from app.ingestion.file_detector import detect_file_type


def test_detects_pdf_docx_html_markdown_and_mismatch(tmp_path: Path) -> None:
    # Real PDF magic
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n")
    r_pdf = detect_file_type(pdf)
    assert r_pdf.detected_type == "pdf"
    assert r_pdf.supported is True
    assert r_pdf.extension_mismatch is False

    # Real DOCX OOXML zip
    docx = tmp_path / "spec.docx"
    with zipfile.ZipFile(docx, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<w:document/>")
    r_docx = detect_file_type(docx)
    assert r_docx.detected_type == "docx"
    assert r_docx.supported is True

    # Disguised HTML saved with .pdf extension -> mismatch warning!
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("<!DOCTYPE html><html><body>hello</body></html>", encoding="utf-8")
    r_fake = detect_file_type(fake_pdf)
    assert r_fake.detected_type == "html"
    assert r_fake.extension_mismatch is True
    assert r_fake.warning is not None

    # Unsupported legacy OLE2 binary
    ole = tmp_path / "legacy.doc"
    ole.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    r_ole = detect_file_type(ole)
    assert r_ole.detected_type == "ole2_legacy"
    assert r_ole.supported is False
