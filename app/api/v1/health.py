"""Health check endpoint probing MySQL, Qdrant, Ollama, Redis, and Search config."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


async def _check_ollama(base_url: str, timeout: float = 3.0) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("name") for m in data.get("models", []) if isinstance(m, dict)]
            return {"status": "ok", "models_count": len(models)}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)[:120]}


@router.get("/health", summary="服务健康检查")
async def health_check(request: Request) -> dict[str, Any]:
    container = request.app.state.container
    settings = container.settings

    mysql_res, qdrant_res, redis_res, ollama_res = await asyncio.gather(
        asyncio.to_thread(container.db_service.health_check),
        asyncio.to_thread(container.vector_store.health_check),
        container.redis_manager.health_check(),
        _check_ollama(settings.ollama_base_url),
    )

    search_status = {
        "provider": settings.web_search_provider,
        "configured": (
            True
            if settings.web_search_provider == "none"
            else bool(settings.tavily_api_key)
            if settings.web_search_provider == "tavily"
            else bool(settings.intranet_search_url)
        ),
    }

    components = {
        "mysql": mysql_res,
        "qdrant": qdrant_res,
        "redis": redis_res,
        "ollama": ollama_res,
        "search": search_status,
    }
    degraded = any(
        isinstance(v, dict) and v.get("status") == "error"
        for k, v in components.items()
        if k != "search"
    )
    return {
        "status": "degraded" if degraded else "ok",
        "app": settings.app_name,
        "env": settings.app_env,
        "components": components,
    }
