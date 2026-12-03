"""Tests for OfflineIngestionPipeline (Docling mock+cache, filename/path project recognition, idempotency)."""

from __future__ import annotations

import csv
from pathlib import Path

from app.core.project_registry import ProjectRegistry
from app.ingestion.docling_converter import DoclingMarkdownConverter
from app.ingestion.file_detector import detect_file_type
from app.ingestion.pipeline import OfflineIngestionPipeline
from app.services.rag.vector_store import QdrantHybridStore
from tests.conftest import ROOT_DIR


class _FakeDoclingDocument:
    def __init__(self, md: str) -> None:
        self._md = md

    def export_to_markdown(self) -> str:
        return self._md


class _FakeDoclingResult:
    def __init__(self, md: str) -> None:
        self.document = _FakeDoclingDocument(md)


class _FakeDoclingConverter:
    def __init__(self) -> None:
        self.calls = 0

    def convert(self, path: str) -> _FakeDoclingResult:
        self.calls += 1
        return _FakeDoclingResult("# PDF 转换标题\n\n这是由 Mock Docling 转换出的正文内容。")


def test_docling_converter_uses_sha256_cache(tmp_path: Path) -> None:
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%fake-content\n")
    cache_dir = tmp_path / "md_cache"

    fake_engine = _FakeDoclingConverter()
    converter = DoclingMarkdownConverter(export_md_dir=cache_dir, converter_instance=fake_engine)
    det = detect_file_type(pdf)

    res1 = converter.convert(det)
    assert res1.converter == "docling"
    assert res1.from_cache is False
    assert fake_engine.calls == 1

    # Second run hits SHA256 cache without calling Docling again
    res2 = converter.convert(det)
    assert res2.converter == "cache"
    assert res2.from_cache is True
    assert fake_engine.calls == 1
    assert res2.markdown == res1.markdown


def test_ingests_sample_knowledge_docs_and_generates_match_report(
    memory_hybrid_store: QdrantHybridStore,
    project_registry: ProjectRegistry,
    tmp_path: Path,
) -> None:
    report_csv = tmp_path / "project_match_report.csv"
    pipeline = OfflineIngestionPipeline(
        store=memory_hybrid_store,
        registry=project_registry,
        converter=DoclingMarkdownConverter(export_md_dir=tmp_path / "md_cache"),
    )

    summary = pipeline.ingest_directory(
        ROOT_DIR / "data" / "knowledge_docs",
        recreate=True,
        report_csv_path=report_csv,
    )
    assert summary.failed_files == 0
    assert summary.ingested_files == 5
    assert summary.total_chunks >= 10
    assert report_csv.exists()

    with report_csv.open("r", encoding="utf-8-sig") as f:
        rows = {row["source_file"]: row for row in csv.DictReader(f)}

    # Priority 1: filename alias match
    hd_row = rows["projects/华东行风控-实施方案(终版).md"]
    assert hd_row["project_names"] == "华东银行智慧风控项目"
    assert hd_row["match_source"] == "filename"

    # Priority 2: parent directory path match (filename has zero project info)
    hn_row = rows["projects/华南农商行风控/实施方案_v2.md"]
    assert hn_row["project_names"] == "华南农商行智慧风控项目"
    assert hn_row["match_source"] == "path"

    # Idempotent re-run keeps exact same point count
    count_before = memory_hybrid_store.client.count(memory_hybrid_store.collection_name).count
    pipeline.ingest_directory(
        ROOT_DIR / "data" / "knowledge_docs",
        recreate=False,
        report_csv_path=report_csv,
    )
    count_after = memory_hybrid_store.client.count(memory_hybrid_store.collection_name).count
    assert count_after == count_before
