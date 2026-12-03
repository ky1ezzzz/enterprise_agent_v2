"""Tests for Qdrant dual-vector Hybrid Search (Dense + Chinese BM25 Sparse + RRF)."""

from __future__ import annotations

from app.core.project_registry import ProjectRegistry
from app.ingestion.pipeline import OfflineIngestionPipeline
from app.services.rag.vector_store import QdrantHybridStore
from tests.conftest import ROOT_DIR


def test_hybrid_dense_and_sparse_modes_on_inmemory_qdrant(
    memory_hybrid_store: QdrantHybridStore,
    project_registry: ProjectRegistry,
) -> None:
    pipeline = OfflineIngestionPipeline(store=memory_hybrid_store, registry=project_registry)
    pipeline.ingest_directory(ROOT_DIR / "data" / "knowledge_docs", recreate=True, report_csv_path=None)

    hybrid_hits = memory_hybrid_store.search("一线城市出差住宿上限600元", mode="hybrid", limit=5)
    dense_hits = memory_hybrid_store.search("一线城市出差住宿上限600元", mode="dense", limit=5)
    sparse_hits = memory_hybrid_store.search("一线城市出差住宿上限600元", mode="sparse", limit=5)

    assert len(hybrid_hits) >= 1
    assert len(dense_hits) >= 1
    assert len(sparse_hits) >= 1
    # Top hybrid result should come from reimbursement policy
    assert any("company_reimbursement_policy.md" in h.metadata.get("source_file", "") for h in hybrid_hits[:3])
    # Contextual header must be embedded in chunk content
    assert "【文档来源】" in hybrid_hits[0].content
    assert "【所属项目】" in hybrid_hits[0].content
