"""Tests for FastAPI v1 endpoints, SessionMemoryStore, and ZERO ingestion API boundary."""

from __future__ import annotations

import ast
from pathlib import Path

import httpx
import pytest

from app.agent.orchestrator import EnterpriseAgentOrchestrator
from app.agent.router import SemanticRouter
from app.core.config import Settings
from app.core.project_registry import ProjectRegistry
from app.core.redis_client import RedisClientManager
from app.ingestion.pipeline import OfflineIngestionPipeline
from app.llm.memory import SessionMemoryStore
from app.main import ServiceContainer, create_app
from app.middleware.rate_limit import InMemoryRateLimiter
from app.schemas.agent import IntentDecision
from app.schemas.sql import SqlQueryResponse
from app.services.rag.knowledge_service import KnowledgeRagService
from app.services.rag.reranker import OllamaReranker
from app.services.rag.scope_resolver import ScopeResolver
from app.services.rag.vector_store import QdrantHybridStore
from app.services.search.sanitizer import QuerySanitizer
from app.services.search.web_search_service import WebSearchService
from app.services.sql.database import MySqlDatabaseService
from tests.conftest import FakeChatModel, ROOT_DIR


class _StubSqlSvc:
    async def query_and_chart(self, question: str, **kwargs) -> SqlQueryResponse:
        return SqlQueryResponse(
            question=question,
            sql="SELECT region, SUM(amount) AS total FROM sales_orders GROUP BY region LIMIT 200",
            columns=["region", "total"],
            rows=[{"region": "华东", "total": 8170000.0}],
            row_count=1,
            insight="华东区销售额为 817 万元。",
        )


def _make_test_app(
    memory_hybrid_store: QdrantHybridStore,
    project_registry: ProjectRegistry,
    tmp_path: Path,
):
    pipeline = OfflineIngestionPipeline(store=memory_hybrid_store, registry=project_registry)
    pipeline.ingest_directory(ROOT_DIR / "data" / "knowledge_docs", recreate=True, report_csv_path=None)

    def route_handler(schema, messages):
        raw_content = str(messages[-1].content)
        marker = "### 用户当前提问\n"
        user_q = raw_content.split(marker, 1)[-1].strip() if marker in raw_content else raw_content
        if "销售额" in user_q:
            return IntentDecision(intent="sql_chart", rewritten_query=user_q, confidence=0.95)
        if "报销" in user_q or "华东行风控" in user_q:
            return IntentDecision(intent="knowledge_rag", rewritten_query=user_q, confidence=0.95)
        return IntentDecision(intent="general_chat", rewritten_query=user_q, confidence=0.9)

    llm = FakeChatModel(text_reply="根据企业资料 [K 1] 作答完成。", structured_handler=route_handler)
    rag_svc = KnowledgeRagService(
        store=memory_hybrid_store,
        scope_resolver=ScopeResolver(project_registry),
        reranker=OllamaReranker(provider="none"),
        llm=llm,
    )
    web_svc = WebSearchService(
        provider=None,
        sanitizer=QuerySanitizer(project_registry),
        reranker=OllamaReranker(provider="none"),
        llm=llm,
    )
    memory = SessionMemoryStore(backend="memory")
    router = SemanticRouter(llm=llm, registry=project_registry, web_search_enabled=False)
    sql_svc = _StubSqlSvc()
    orchestrator = EnterpriseAgentOrchestrator(
        router=router,
        sql_service=sql_svc,  # type: ignore[arg-type]
        rag_service=rag_svc,
        web_service=web_svc,
        llm=llm,
        memory=memory,
    )
    settings = Settings(
        rate_limit_backend="memory",
        session_memory_backend="memory",
        audit_log_path=str(tmp_path / "api_audit.jsonl"),
        web_search_provider="none",
    )
    container = ServiceContainer(
        settings=settings,
        project_registry=project_registry,
        redis_manager=RedisClientManager(redis_url="redis://localhost:6379/0"),
        rate_limiter=InMemoryRateLimiter(max_rpm=15, max_concurrent=2),
        memory=memory,
        db_service=MySqlDatabaseService(dsn="sqlite:///:memory:"),
        vector_store=memory_hybrid_store,
        reranker=OllamaReranker(provider="none"),
        sql_service=sql_svc,  # type: ignore[arg-type]
        rag_service=rag_svc,
        web_service=web_svc,
        router=router,
        orchestrator=orchestrator,
    )
    return create_app(settings=settings, container=container)


@pytest.mark.asyncio
async def test_api_endpoints_and_zero_ingestion_routes(
    memory_hybrid_store: QdrantHybridStore,
    project_registry: ProjectRegistry,
    tmp_path: Path,
) -> None:
    app = _make_test_app(memory_hybrid_store, project_registry, tmp_path)

    # 1. Strict OpenAPI assertion: NO document upload / chunk / ingest / embed endpoints
    openapi = app.openapi()
    paths = list(openapi.get("paths", {}).keys())
    forbidden_keywords = ("upload", "ingest", "chunk", "embed", "index", "document")
    for p in paths:
        assert not any(k in p.lower() for k in forbidden_keywords), f"Forbidden ingestion route found: {p}"

    # 2. Strict static import check: app/api/ and app/main.py must NEVER import app.ingestion
    for py_file in [ROOT_DIR / "app" / "main.py", *(ROOT_DIR / "app" / "api").rglob("*.py")]:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "ingestion" not in alias.name, f"Forbidden import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "ingestion" not in mod, f"Forbidden import in {py_file}"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Projects list
        r_proj = await client.get("/api/v1/projects")
        assert r_proj.status_code == 200
        assert r_proj.json()["count"] >= 3

        # Agent chat (RAG alias isolation)
        r_chat = await client.post(
            "/api/v1/agent/chat",
            headers={"X-User-ID": "tester"},
            json={"message": "华东行风控项目的预算和工期是多少？", "session_id": "s1"},
        )
        assert r_chat.status_code == 200
        data = r_chat.json()
        assert data["intent"] == "knowledge_rag"
        assert data["request_id"] == r_chat.headers["X-Request-ID"]
        assert all("华东银行智慧风控项目" in c["project_names"] for c in data["citations"])

        # Direct SQL query endpoint
        r_sql = await client.post(
            "/api/v1/sql/query",
            headers={"X-User-ID": "tester"},
            json={"question": "统计各区销售额"},
        )
        assert r_sql.status_code == 200
        assert r_sql.json()["row_count"] == 1

        # Direct knowledge search endpoint
        r_rag = await client.post(
            "/api/v1/knowledge/search",
            headers={"X-User-ID": "tester"},
            json={"query": "一线城市住宿上限", "generate_answer": False},
        )
        assert r_rag.status_code == 200
        assert len(r_rag.json()["citations"]) >= 1

        # Direct web search endpoint (disabled degrades cleanly)
        r_web = await client.post(
            "/api/v1/search/web",
            headers={"X-User-ID": "tester"},
            json={"query": "行业新闻"},
        )
        assert r_web.status_code == 200
        assert r_web.json()["provider"] == "none"

        # Validation error returns sanitized error schema
        r_val = await client.post("/api/v1/agent/chat", json={"message": ""})
        assert r_val.status_code == 422
        assert r_val.json()["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_session_memory_store_in_memory_and_max_turns() -> None:
    mem = SessionMemoryStore(backend="memory", max_turns=2)
    await mem.append_turn("s1", "q1", "a1")
    await mem.append_turn("s1", "q2", "a2")
    await mem.append_turn("s1", "q3", "a3")
    hist = await mem.get_history("s1")
    # max_turns=2 keeps last 4 messages (q2, a2, q3, a3)
    assert len(hist) == 4
    assert hist[0].content == "q2"
    assert hist[-1].content == "a3"
    await mem.clear("s1")
    assert await mem.get_history("s1") == []
