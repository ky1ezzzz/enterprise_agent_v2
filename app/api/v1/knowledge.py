"""Direct Enterprise Knowledge Base Hybrid RAG search endpoint (query-only, zero ingestion)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.middleware.context import get_request_id, record_audit_field
from app.schemas.rag import KnowledgeSearchRequest, KnowledgeSearchResponse

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])


@router.post("/search", response_model=KnowledgeSearchResponse, summary="企业知识库混合检索问答")
async def knowledge_search(payload: KnowledgeSearchRequest, request: Request) -> KnowledgeSearchResponse:
    record_audit_field(intent="knowledge_rag", raw_query=payload.query, session_id=payload.session_id)
    rag_service = request.app.state.container.rag_service
    result = await rag_service.search_and_answer(
        payload.query,
        explicit_projects=payload.project_names,
        doc_type=payload.doc_type,
        search_mode=payload.search_mode,
        use_rerank=payload.use_rerank,
        top_n=payload.top_n,
        generate_answer=payload.generate_answer,
    )
    result.request_id = get_request_id()
    return result
