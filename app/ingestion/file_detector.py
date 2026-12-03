"""True file type detection using magic bytes, OOXML ZIP inspection, and text encoding probing."""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_TYPES: frozenset[str] = frozenset(
    {"pdf", "docx", "pptx", "xlsx", "html", "markdown", "txt", "csv"}
)

_EXT_TO_TYPE: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "txt",
    ".csv": "csv",
}


@dataclass(frozen=True)
class FileDetectionResult:
    path: Path
    declared_type: str
    detected_type: str
    encoding: str | None = None
    extension_mismatch: bool = False
    supported: bool = True
    warning: str | None = None


def _detect_ooxml_type(path: Path) -> str | None:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if any(n.startswith("word/") for n in names):
                return "docx"
            if any(n.startswith("ppt/") for n in names):
                return "pptx"
            if any(n.startswith("xl/") for n in names):
                return "xlsx"
    except zipfile.BadZipFile:
        return None
    return None


def _probe_text_encoding(raw: bytes) -> str | None:
    # Reject binary data containing NUL bytes
    if b"\x00" in raw[:4096]:
        return None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return None


def detect_file_type(file_path: str | Path) -> FileDetectionResult:
    """Detect true document type by magic bytes, OOXML structure, and text heuristics."""
    path = Path(file_path)
    ext = path.suffix.lower()
    declared = _EXT_TO_TYPE.get(ext, ext.lstrip(".") or "unknown")

    if not path.is_file():
        return FileDetectionResult(
            path=path,
            declared_type=declared,
            detected_type="missing",
            supported=False,
            warning=f"File does not exist: {path}",
        )

    header = path.read_bytes()[:8192]
    detected = "unknown"
    encoding: str | None = None

    # 1. PDF magic bytes
    if header.startswith(b"%PDF-"):
        detected = "pdf"
    # 2. ZIP / OOXML magic bytes
    elif header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        ooxml = _detect_ooxml_type(path)
        detected = ooxml or "zip"
    # 3. Legacy OLE2 Office binary (unsupported by Docling directly)
    elif header.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        detected = "ole2_legacy"
    else:
        encoding = _probe_text_encoding(header)
        if encoding is not None:
            sample = header.decode(encoding, errors="ignore").lstrip()
            lower_sample = sample[:512].lower()
            if (
                lower_sample.startswith("<!doctype html")
                or lower_sample.startswith("<html")
                or ("<html" in lower_sample and "<body" in lower_sample)
            ):
                detected = "html"
            elif declared in ("markdown", "csv"):
                detected = declared
            elif sample.startswith("# ") or "\n## " in sample or "\n### " in sample:
                detected = "markdown"
            else:
                detected = "txt"
        else:
            detected = "binary"

    mismatch = declared != detected and not (declared == "txt" and detected == "markdown")
    supported = detected in SUPPORTED_TYPES
    warning: str | None = None
    if mismatch:
        warning = f"Extension '{ext}' declares '{declared}', but content detected as '{detected}'"
        logger.warning("%s: %s", path.name, warning)
    elif not supported:
        warning = f"Unsupported file type '{detected}' for {path.name}"
        logger.warning(warning)

    return FileDetectionResult(
        path=path,
        declared_type=declared,
        detected_type=detected,
        encoding=encoding,
        extension_mismatch=mismatch,
        supported=supported,
        warning=warning,
    )
