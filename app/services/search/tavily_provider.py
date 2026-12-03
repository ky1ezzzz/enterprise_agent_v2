"""Tavily web search provider powered by langchain-tavily."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.exceptions import SearchServiceError
from app.services.search.base import SearchHit

logger = logging.getLogger(__name__)


class TavilySearchProvider:
    """Default external web search provider using Tavily API."""

    name: str = "tavily"
    is_external: bool = True

    def __init__(
        self,
        *,
        api_key: str,
        search_depth: str = "basic",
        timeout_seconds: float = 15.0,
        tool_instance: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.search_depth = search_depth
        self.timeout_seconds = timeout_seconds
        self._tool = tool_instance

    def _get_tool(self, max_results: int) -> Any:
        if self._tool is not None:
            return self._tool
        if not self.api_key:
            raise SearchServiceError(
                public_message="联网搜索服务尚未配置 API Key",
                internal_detail="TAVILY_API_KEY is empty",
            )
        from langchain_tavily import TavilySearch

        return TavilySearch(
            max_results=max_results,
            search_depth=self.search_depth,
            tavily_api_key=self.api_key,
        )

    async def search(self, query: str, *, max_results: int = 6) -> list[SearchHit]:
        tool = self._get_tool(max_results)
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(tool.invoke, {"query": query}),
                timeout=self.timeout_seconds,
            )
        except Exception as exc:
            raise SearchServiceError(
                public_message="外部联网搜索暂时不可用，请稍后重试",
                internal_detail=f"Tavily search error: {exc}",
            ) from exc

        items: list[dict[str, Any]] = []
        if isinstance(raw, dict) and isinstance(raw.get("results"), list):
            items = raw["results"]
        elif isinstance(raw, list):
            items = [x for x in raw if isinstance(x, dict)]

        hits: list[SearchHit] = []
        for item in items[:max_results]:
            hits.append(
                SearchHit(
                    title=str(item.get("title") or "无标题"),
                    url=str(item.get("url") or ""),
                    content=str(item.get("content") or item.get("snippet") or ""),
                    score=float(item.get("score") or 0.0),
                    published_at=item.get("published_date") or item.get("published_at"),
                    provider=self.name,
                )
            )
        return hits
