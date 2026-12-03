"""Tests for SemanticRouter (5 intents + provider=none guard) and Orchestrator (hybrid fault isolation & SSE)."""

from __future__ import annotations

import pytest

from app.agent.orchestrator import EnterpriseAgentOrchestrator
from app.agent.router import SemanticRouter
from app.core.project_registry import ProjectRegistry
from app.llm.memory import SessionMemoryStore
from app.schemas.agent import AgentChatRequest, IntentDecision, SubQueries
from app.schemas.rag import KnowledgeSearchResponse, RagCitation
from app.schemas.search import WebSearchCitation, WebSearchResponse
from app.schemas.sql import SqlQueryResponse
from tests.conftest import FakeChatModel


class _StubSqlService:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def query_and_chart(self, question: str, **kwargs) -> SqlQueryResponse:
        if self.fail:
            raise RuntimeError("Simulated DB timeout")
        return SqlQueryResponse(
            question=question,
            sql="SELECT region, SUM(amount) AS total FROM sales_orders GROUP BY region LIMIT 200",
            columns=["region", "total"],
            rows=[{"region": "华东", "total": 8170000.0}],
            row_count=1,
            insight="华东区销售额最高，达 817 万元。",
        )


class _StubRagService:
    async def search_and_answer(self, query: str, **kwargs) -> KnowledgeSearchResponse:
        return KnowledgeSearchResponse(
            query=query,
            answer="根据 [K 1]，预算执行率超过 60% 触发预警。",
            resolved_projects=[],
            citations=[
                RagCitation(
                    index=1,
                    doc_id="doc1",
                    file_name="bi_metrics_glossary.md",
                    source_file="bi_metrics_glossary.md",
                    project_names=[],
                    score=0.88,
                    snippet="半年度预算执行率超过60%触发预警",
                )
            ],
        )


class _StubWebService:
    enabled = True

    async def search_and_answer(self, query: str, **kwargs) -> WebSearchResponse:
        return WebSearchResponse(
            query=query,
            sanitized_query=query,
            provider="tavily",
            answer="行业趋势 [W 1]。",
            citations=[WebSearchCitation(index=1, title="行业报告", url="https://example.com/r", snippet="趋势")],
        )


@pytest.mark.asyncio
async def test_router_guards_web_search_when_disabled(project_registry: ProjectRegistry) -> None:
    def structured(schema, messages):
        return IntentDecision(intent="web_search", rewritten_query="最新政策", confidence=0.9)

    router = SemanticRouter(
        llm=FakeChatModel(structured_handler=structured),
        registry=project_registry,
        web_search_enabled=False,
    )
    dec = await router.route("搜一下最新行业政策")
    assert dec.intent == "general_chat"
    assert dec.sub_queries.web is None


@pytest.mark.asyncio
async def test_hybrid_parallel_fault_isolation_and_sse_events(project_registry: ProjectRegistry) -> None:
    def structured(schema, messages):
        return IntentDecision(
            intent="hybrid",
            rewritten_query="统计销售额并查看口径",
            sub_queries=SubQueries(sql="统计各区销售额", knowledge="查看预算执行率口径"),
            confidence=0.95,
        )

    llm = FakeChatModel(
        text_reply="综合分析：虽数据库通道异常，但根据知识库 [K 1] 口径已为您说明。",
        structured_handler=structured,
    )
    router = SemanticRouter(llm=llm, registry=project_registry, web_search_enabled=True)
    orchestrator = EnterpriseAgentOrchestrator(
        router=router,
        sql_service=_StubSqlService(fail=True),  # type: ignore[arg-type]
        rag_service=_StubRagService(),  # type: ignore[arg-type]
        web_service=_StubWebService(),  # type: ignore[arg-type]
        llm=llm,
        memory=SessionMemoryStore(backend="memory"),
    )

    req = AgentChatRequest(message="查销售额并说明预算预警口径", session_id="s1")
    resp = await orchestrator.chat(req)
    assert resp.intent == "hybrid"
    assert resp.sql_result is None
    assert resp.rag_result is not None
    assert len(resp.warnings) == 1
    assert "数据库查询" in resp.warnings[0]

    # Verify SSE event sequence
    events: list[str] = []
    async for chunk in orchestrator.stream_chat(req):
        for line in chunk.splitlines():
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
    assert "status" in events
    assert "intent" in events
    assert "citations" in events
    assert "token" in events
    assert events[-1] == "done"
