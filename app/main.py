"""FastAPI application factory assembling services, pure ASGI middlewares, and static test UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from qdrant_client import QdrantClient

from app.agent.orchestrator import EnterpriseAgentOrchestrator
from app.agent.router import SemanticRouter
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.core.project_registry import ProjectRegistry
from app.core.redis_client import RedisClientManager
from app.llm.factory import create_chat_model, create_embeddings
from app.llm.memory import SessionMemoryStore
from app.middleware.audit import AuditLogMiddleware
from app.middleware.context import get_request_id, record_audit_field
from app.middleware.exception_timeout import ExceptionTimeoutMiddleware
from app.middleware.rate_limit import (
    InMemoryRateLimiter,
    RateLimiterBackend,
    RedisRateLimiter,
    UserRateLimitMiddleware,
)
from app.services.rag.knowledge_service import KnowledgeRagService
from app.services.rag.reranker import OllamaReranker
from app.services.rag.scope_resolver import ScopeResolver
from app.services.rag.sparse_encoder import ChineseBM25SparseEncoder
from app.services.rag.vector_store import QdrantHybridStore
from app.services.search.factory import create_search_provider
from app.services.search.sanitizer import QuerySanitizer
from app.services.search.web_search_service import WebSearchService
from app.services.sql.chart_builder import EChartsOptionBuilder
from app.services.sql.database import MySqlDatabaseService
from app.services.sql.text_to_sql import TextToSqlService
from app.services.sql.validator import ReadOnlySqlValidator

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"


@dataclass
class ServiceContainer:
    settings: Settings
    project_registry: ProjectRegistry
    redis_manager: RedisClientManager
    rate_limiter: RateLimiterBackend
    memory: SessionMemoryStore
    db_service: MySqlDatabaseService
    vector_store: QdrantHybridStore
    reranker: OllamaReranker
    sql_service: TextToSqlService
    rag_service: KnowledgeRagService
    web_service: WebSearchService
    router: SemanticRouter
    orchestrator: EnterpriseAgentOrchestrator

    async def aclose(self) -> None:
        self.db_service.dispose()
        await self.redis_manager.close()


def build_default_container(settings: Settings) -> ServiceContainer:
    registry = ProjectRegistry(
        yaml_path=settings.project_registry_path,
        fuzzy_threshold=settings.project_fuzzy_threshold,
    )
    redis_manager = RedisClientManager(
        redis_url=settings.redis_url,
        socket_timeout=settings.redis_socket_timeout_seconds,
        key_prefix=settings.redis_key_prefix,
    )

    if settings.rate_limit_backend == "memory":
        rate_limiter: RateLimiterBackend = InMemoryRateLimiter(
            max_rpm=settings.rate_limit_requests_per_minute,
            max_concurrent=settings.rate_limit_max_concurrent,
            lease_seconds=settings.rate_limit_concurrency_lease_seconds,
        )
    else:
        rate_limiter = RedisRateLimiter(
            redis_manager=redis_manager,
            max_rpm=settings.rate_limit_requests_per_minute,
            max_concurrent=settings.rate_limit_max_concurrent,
            lease_seconds=settings.rate_limit_concurrency_lease_seconds,
            fail_open=settings.rate_limit_fail_open,
        )

    memory = SessionMemoryStore(
        backend=settings.session_memory_backend,
        redis_manager=redis_manager,
        max_turns=settings.session_max_turns,
        ttl_seconds=settings.session_ttl_seconds,
    )

    llm = create_chat_model(settings)
    embeddings = create_embeddings(settings)

    db_service = MySqlDatabaseService(
        dsn=settings.mysql_dsn,
        allowed_tables=settings.allowed_tables_set,
        query_timeout_seconds=settings.sql_query_timeout_seconds,
        schema_cache_ttl_seconds=settings.sql_schema_cache_ttl_seconds,
    )
    sql_validator = ReadOnlySqlValidator(
        allowed_tables=settings.allowed_tables_set,
        max_rows=settings.sql_max_rows,
    )
    sql_service = TextToSqlService(
        llm=llm,
        db_service=db_service,
        validator=sql_validator,
        chart_builder=EChartsOptionBuilder(),
        max_retries=settings.sql_max_retries,
        max_rows=settings.sql_max_rows,
    )

    if settings.qdrant_mode == "local":
        qdrant_client = QdrantClient(path=settings.qdrant_local_path)
    else:
        qdrant_client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    sparse_encoder = ChineseBM25SparseEncoder(title_boost=settings.rag_title_boost)
    vector_store = QdrantHybridStore(
        client=qdrant_client,
        collection_name=settings.qdrant_collection_name,
        embeddings=embeddings,
        sparse_encoder=sparse_encoder,
    )
    reranker = OllamaReranker(
        provider=settings.rerank_provider,
        ollama_base_url=settings.ollama_base_url,
        model=settings.ollama_rerank_model,
        http_url=settings.rerank_http_url,
        http_api_key=settings.rerank_http_api_key,
        concurrency=settings.rerank_concurrency,
        timeout_seconds=settings.rerank_timeout_seconds,
        top_n=settings.rag_rerank_top_n,
    )
    rag_service = KnowledgeRagService(
        store=vector_store,
        scope_resolver=ScopeResolver(registry),
        reranker=reranker,
        llm=llm,
        default_search_mode=settings.rag_search_mode,
        dense_top_k=settings.rag_dense_top_k,
        sparse_top_k=settings.rag_sparse_top_k,
        fusion_top_k=settings.rag_fusion_top_k,
        rerank_top_n=settings.rag_rerank_top_n,
        max_chunks_per_doc=settings.rag_max_chunks_per_doc,
    )

    search_provider = create_search_provider(settings)
    web_service = WebSearchService(
        provider=search_provider,
        sanitizer=QuerySanitizer(registry),
        reranker=reranker,
        llm=llm,
        allow_internal_terms=settings.web_search_allow_internal_terms,
        default_max_results=settings.web_search_max_results,
    )

    router = SemanticRouter(
        llm=llm,
        registry=registry,
        web_search_enabled=web_service.enabled,
    )
    orchestrator = EnterpriseAgentOrchestrator(
        router=router,
        sql_service=sql_service,
        rag_service=rag_service,
        web_service=web_service,
        llm=llm,
        memory=memory,
    )

    return ServiceContainer(
        settings=settings,
        project_registry=registry,
        redis_manager=redis_manager,
        rate_limiter=rate_limiter,
        memory=memory,
        db_service=db_service,
        vector_store=vector_store,
        reranker=reranker,
        sql_service=sql_service,
        rag_service=rag_service,
        web_service=web_service,
        router=router,
        orchestrator=orchestrator,
    )


def create_app(
    *,
    settings: Settings | None = None,
    container: ServiceContainer | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)
    svc_container = container or build_default_container(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        yield
        await application.state.container.aclose()

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="企业 AI Agent（FastAPI + LangChain）：语义识别查数画图、本地混合检索 RAG、联网/内网检索与企业级中间件防护",
        lifespan=lifespan,
    )
    app.state.container = svc_container

    # Unified sanitized validation error response (never leaks internals)
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = get_request_id()
        record_audit_field(
            status_code=422,
            error_code="VALIDATION_ERROR",
            error_detail_internal=str(exc.errors())[:400],
        )
        return JSONResponse(
            status_code=422,
            headers={"X-Request-ID": req_id},
            content={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "请求参数格式不正确，请检查必填字段后重试",
                    "request_id": req_id,
                }
            },
        )

    # Pure ASGI Middleware Onion (last added runs outermost):
    # Incoming -> AuditLogMiddleware (outer) -> ExceptionTimeoutMiddleware (middle) -> UserRateLimitMiddleware (inner) -> Routes
    app.add_middleware(
        UserRateLimitMiddleware,
        limiter=svc_container.rate_limiter,
        enabled=cfg.rate_limit_enabled,
    )
    app.add_middleware(
        ExceptionTimeoutMiddleware,
        global_timeout_seconds=cfg.global_request_timeout_seconds,
        stream_timeout_seconds=cfg.stream_request_timeout_seconds,
    )
    app.add_middleware(
        AuditLogMiddleware,
        enabled=cfg.audit_log_enabled,
        log_path=cfg.audit_log_path,
        retention_days=cfg.audit_log_retention_days,
    )

    app.include_router(api_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> Any:
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": f"{cfg.app_name} is running. Visit /docs for API reference."}

    return app


app = create_app()
