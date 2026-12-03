"""Direct Text-to-SQL + ECharts query endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.middleware.context import get_request_id, record_audit_field
from app.schemas.sql import SqlQueryRequest, SqlQueryResponse

router = APIRouter(prefix="/api/v1/sql", tags=["sql"])


@router.post("/query", response_model=SqlQueryResponse, summary="自然语言生成 SQL 查数并输出图表配置")
async def sql_query(payload: SqlQueryRequest, request: Request) -> SqlQueryResponse:
    record_audit_field(intent="sql_chart", raw_query=payload.question, session_id=payload.session_id)
    sql_service = request.app.state.container.sql_service
    result = await sql_service.query_and_chart(
        payload.question,
        chart_hint=payload.chart_hint,
    )
    result.request_id = get_request_id()
    return result
