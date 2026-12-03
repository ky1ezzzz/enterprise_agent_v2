"""Main Agent chat (sync JSON & SSE stream) and project list endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.schemas.agent import AgentChatRequest, AgentChatResponse

router = APIRouter(prefix="/api/v1", tags=["agent"])


@router.post("/agent/chat", response_model=AgentChatResponse, summary="企业 Agent 智能问答（同步 JSON）")
async def agent_chat(payload: AgentChatRequest, request: Request) -> AgentChatResponse:
    orchestrator = request.app.state.container.orchestrator
    return await orchestrator.chat(payload)


@router.post("/agent/chat/stream", summary="企业 Agent 智能问答（SSE 流式）")
async def agent_chat_stream(payload: AgentChatRequest, request: Request) -> StreamingResponse:
    orchestrator = request.app.state.container.orchestrator
    return StreamingResponse(
        orchestrator.stream_chat(payload),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/projects", summary="获取企业项目名单（用于前端筛选与提示）")
async def list_projects(request: Request) -> dict[str, object]:
    registry = request.app.state.container.project_registry
    projects = registry.list_projects()
    return {"count": len(projects), "projects": projects}
