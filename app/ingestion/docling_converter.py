"""Docling-powered converter normalizing non-Markdown files to Markdown with SHA256 caching."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ingestion.file_detector import FileDetectionResult

logger = logging.getLogger(__name__)


@dataclass
class ConversionResult:
    markdown: str
    sha256: str
    from_cache: bool = False
    converter: str = "direct"
    cached_md_path: Path | None = None


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class DoclingMarkdownConverter:
    """Converts PDF/DOCX/PPTX/XLSX/HTML via Docling to Markdown; reuses converter instance."""

    def __init__(
        self,
        *,
        export_md_dir: str | Path | None = None,
        converter_instance: Any | None = None,
    ) -> None:
        self.export_md_dir = Path(export_md_dir) if export_md_dir else None
        if self.export_md_dir:
            self.export_md_dir.mkdir(parents=True, exist_ok=True)
        self._converter: Any | None = converter_instance

    def _get_docling_converter(self) -> Any:
        if self._converter is None:
            # Lazy import so offline tests and pure-MD runs don't pay PyTorch/Docling load cost
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
        return self._converter

    def _cache_file_path(self, source_path: Path, sha256: str) -> Path | None:
        if not self.export_md_dir:
            return None
        safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in source_path.stem)[:60]
        return self.export_md_dir / f"{safe_stem}_{sha256[:12]}.md"

    def convert(self, detection: FileDetectionResult) -> ConversionResult:
        path = detection.path
        sha256 = compute_file_sha256(path)
        cache_path = self._cache_file_path(path, sha256)

        if cache_path and cache_path.exists():
            logger.info("Using cached Markdown for %s (%s)", path.name, cache_path.name)
            return ConversionResult(
                markdown=cache_path.read_text(encoding="utf-8"),
                sha256=sha256,
                from_cache=True,
                converter="cache",
                cached_md_path=cache_path,
            )

        # Markdown / plain text / CSV can be read directly without invoking Docling ML models
        if detection.detected_type in ("markdown", "txt", "csv"):
            enc = detection.encoding or "utf-8"
            text = path.read_text(encoding=enc, errors="replace")
            if detection.detected_type == "txt":
                markdown = f"# {path.stem}\n\n{text.strip()}\n"
                used = "text_to_md"
            elif detection.detected_type == "csv":
                markdown = f"# {path.stem}\n\n```csv\n{text.strip()}\n```\n"
                used = "csv_to_md"
            else:
                markdown = text
                used = "direct_md"
        else:
            converter = self._get_docling_converter()
            result = converter.convert(str(path))
            markdown = result.document.export_to_markdown()
            used = "docling"

        if cache_path:
            cache_path.write_text(markdown, encoding="utf-8")

        return ConversionResult(
            markdown=markdown,
            sha256=sha256,
            from_cache=False,
            converter=used,
            cached_md_path=cache_path,
        )
