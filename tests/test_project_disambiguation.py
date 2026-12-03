"""Tests for 5-layer project disambiguation preventing cross-project confusion on identical templates."""

from __future__ import annotations

import pytest

from app.core.project_registry import ProjectRegistry
from app.ingestion.pipeline import OfflineIngestionPipeline
from app.services.rag.knowledge_service import KnowledgeRagService
from app.services.rag.reranker import OllamaReranker
from app.services.rag.scope_resolver import ScopeResolver
from app.services.rag.vector_store import QdrantHybridStore
from tests.conftest import FakeChatModel, ROOT_DIR


@pytest.mark.asyncio
async def test_single_project_alias_hard_isolation_and_multi_project_compare(
    memory_hybrid_store: QdrantHybridStore,
    project_registry: ProjectRegistry,
) -> None:
    pipeline = OfflineIngestionPipeline(store=memory_hybrid_store, registry=project_registry)
    pipeline.ingest_directory(ROOT_DIR / "data" / "knowledge_docs", recreate=True, report_csv_path=None)

    rag = KnowledgeRagService(
        store=memory_hybrid_store,
        scope_resolver=ScopeResolver(project_registry),
        reranker=OllamaReranker(provider="none"),
        llm=FakeChatModel(text_reply="根据 [K 1] 回答完成。"),
    )

    # 1. Alias query for East China Bank (filename-matched doc) -> ZERO chunks from South China Rural Bank!
    res_hd = await rag.search_and_answer("华东行风控项目的预算和工期是多少？")
    assert res_hd.resolved_projects == ["华东银行智慧风控项目"]
    assert res_hd.scope_fallback is False
    assert len(res_hd.citations) >= 1
    for cite in res_hd.citations:
        assert "华东银行智慧风控项目" in cite.project_names
        assert "华南农商行智慧风控项目" not in cite.project_names

    # 2. Alias query for South China Rural Bank (parent-dir path-matched doc) -> ZERO chunks from East China!
    res_hn = await rag.search_and_answer("华南农商风控项目的预算和数据库是什么？")
    assert res_hn.resolved_projects == ["华南农商行智慧风控项目"]
    assert res_hn.scope_fallback is False
    assert len(res_hn.citations) >= 1
    for cite in res_hn.citations:
        assert "华南农商行智慧风控项目" in cite.project_names
        assert "华东银行智慧风控项目" not in cite.project_names

    # 3. Multi-project comparison -> returns chunks from BOTH projects via quota merge!
    res_both = await rag.search_and_answer("对比华东行风控和华南农商风控两个项目的预算和工期")
    assert set(res_both.resolved_projects) == {"华东银行智慧风控项目", "华南农商行智慧风控项目"}
    cited_projects = {p for c in res_both.citations for p in c.project_names}
    assert cited_projects == {"华东银行智慧风控项目", "华南农商行智慧风控项目"}

    # 4. Project with 0 indexed docs -> graceful fallback to global corpus with scope_fallback=True
    res_empty = await rag.search_and_answer("北方能源中台的报销规范是什么？")
    assert res_empty.resolved_projects == ["北方能源数据中台项目"]
    assert res_empty.scope_fallback is True
    assert len(res_empty.citations) >= 1
