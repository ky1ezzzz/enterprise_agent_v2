"""Offline ingestion pipeline orchestrating detection, Docling conversion, project matching, chunking & Qdrant upsert."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.core.project_registry import ProjectRegistry
from app.ingestion.chunker import ContextualMarkdownChunker
from app.ingestion.docling_converter import DoclingMarkdownConverter
from app.ingestion.file_detector import detect_file_type
from app.ingestion.metadata_parser import DocumentMetadata, parse_document_metadata
from app.services.rag.vector_store import QdrantHybridStore

logger = logging.getLogger(__name__)


@dataclass
class IngestFileRecord:
    source_file: str
    file_type: str
    status: str  # ingested | skipped | failed
    chunk_count: int = 0
    project_names: list[str] = field(default_factory=list)
    match_source: str = ""
    match_confidence: float = 0.0
    matched_term: str = ""
    converter: str = ""
    error: str = ""


@dataclass
class IngestSummary:
    total_files: int = 0
    ingested_files: int = 0
    skipped_files: int = 0
    failed_files: int = 0
    total_chunks: int = 0
    report_path: Path | None = None
    records: list[IngestFileRecord] = field(default_factory=list)


class OfflineIngestionPipeline:
    """Runs strictly offline (CLI). Never imported by FastAPI HTTP layer."""

    def __init__(
        self,
        *,
        store: QdrantHybridStore,
        registry: ProjectRegistry,
        converter: DoclingMarkdownConverter | None = None,
        chunker: ContextualMarkdownChunker | None = None,
        llm_matcher: Callable[[str, str, str, list[str]], list[str]] | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.converter = converter or DoclingMarkdownConverter()
        self.chunker = chunker or ContextualMarkdownChunker()
        self.llm_matcher = llm_matcher

    def ingest_directory(
        self,
        input_dir: str | Path,
        *,
        recreate: bool = False,
        report_csv_path: str | Path | None = "./reports/ingest/project_match_report.csv",
    ) -> IngestSummary:
        base_dir = Path(input_dir)
        if not base_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {base_dir}")

        self.store.ensure_collection(recreate=recreate)

        files = sorted(p for p in base_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
        summary = IngestSummary(total_files=len(files))

        for file_path in files:
            try:
                rel_posix = file_path.resolve().relative_to(base_dir.resolve()).as_posix()
            except ValueError:
                rel_posix = file_path.name

            detection = detect_file_type(file_path)
            if not detection.supported:
                summary.skipped_files += 1
                summary.records.append(
                    IngestFileRecord(
                        source_file=rel_posix,
                        file_type=detection.detected_type,
                        status="skipped",
                        error=detection.warning or "Unsupported file type",
                    )
                )
                continue

            try:
                conv = self.converter.convert(detection)
                meta: DocumentMetadata = parse_document_metadata(
                    detection=detection,
                    base_dir=base_dir,
                    sha256=conv.sha256,
                    markdown_text=conv.markdown,
                    registry=self.registry,
                    llm_matcher=self.llm_matcher,
                )
                chunks = self.chunker.chunk(conv.markdown, meta)
                # Delete stale points for this doc_id before idempotent upsert
                self.store.delete_document_points(meta.doc_id)
                count = self.store.upsert_chunks(chunks)

                summary.ingested_files += 1
                summary.total_chunks += count
                summary.records.append(
                    IngestFileRecord(
                        source_file=meta.source_file,
                        file_type=meta.file_type,
                        status="ingested",
                        chunk_count=count,
                        project_names=meta.project_names,
                        match_source=meta.match_source,
                        match_confidence=meta.match_confidence,
                        matched_term=meta.matched_term,
                        converter=conv.converter,
                    )
                )
                logger.info(
                    "Ingested %s -> chunks=%d, projects=%s (via %s, conf=%.2f)",
                    meta.source_file,
                    count,
                    meta.project_names or ["<general>"],
                    meta.match_source,
                    meta.match_confidence,
                )
            except Exception as exc:
                logger.exception("Failed to ingest %s: %s", rel_posix, exc)
                summary.failed_files += 1
                summary.records.append(
                    IngestFileRecord(
                        source_file=rel_posix,
                        file_type=detection.detected_type,
                        status="failed",
                        error=str(exc),
                    )
                )

        if report_csv_path:
            rpath = Path(report_csv_path)
            self._write_report(rpath, summary.records)
            summary.report_path = rpath

        return summary

    @staticmethod
    def _write_report(path: Path, records: list[IngestFileRecord]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "source_file",
                    "file_type",
                    "status",
                    "chunk_count",
                    "project_names",
                    "match_source",
                    "match_confidence",
                    "matched_term",
                    "converter",
                    "error",
                ]
            )
            for r in records:
                writer.writerow(
                    [
                        r.source_file,
                        r.file_type,
                        r.status,
                        r.chunk_count,
                        "|".join(r.project_names),
                        r.match_source,
                        f"{r.match_confidence:.2f}",
                        r.matched_term,
                        r.converter,
                        r.error,
                    ]
                )
