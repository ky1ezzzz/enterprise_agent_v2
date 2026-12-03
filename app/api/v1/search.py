"""Direct Web / Intranet search endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.middleware.context import get_request_id, record_audit_field
from app.schemas.search import WebSearchRequest, WebSearchResponse

router = APIRouter(prefix="/api/v1/search", tags=["search"])


@router.post("/web", response_model=WebSearchResponse, summary="联网 / 内网实时搜索问答")
async def web_search(payload: WebSearchRequest, request: Request) -> WebSearchResponse:
    record_audit_field(intent="web_search", raw_query=payload.query, session_id=payload.session_id)
    web_service = request.app.state.container.web_service
    result = await web_service.search_and_answer(
        payload.query,
        max_results=payload.max_results,
        generate_answer=payload.generate_answer,
    )
    result.request_id = get_request_id()
    return result
